import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optimistix as optx
import optax
import time
import matplotlib.pyplot as plt
from functools import partial

from plot_utils import plot_design
from typing import NamedTuple

jax.config.update("jax_enable_x64", True)

import metatopia as mtp

default_topopt_config = lambda: mtp.TopOptConfig(Nx=64,
                                                 Ny=64,
                                                 target_vf=0.1,
                                                 young=1.0,
                                                 poisson=0.3,
                                                 young_min=1e-9,
                                                 penalty=3.0)


def main(n_iters: int,
         batch_size: int,
         key: jax.random.PRNGKey,
         cfg: mtp.TopOptConfig = default_topopt_config()):
    
    data_key, model_key = jax.random.split(key)

    domain = mtp.Domain(shape=(cfg.Ny, cfg.Nx))

    # Multiple problems - for use with vmap
    problems = mtp.problems.generate_random_2D_problem_batch(
        batch_size, domain, cfg.target_vf, 10.0, data_key)

    # Hoyer filter
    hoyer_filter = mtp.filters.get_hoyer_filter(cfg)

    # Set up the FEA solver
    solver = mtp.solver.setup_solver_cvxopt(cfg)

    # Set up the model for generating the design field
    model = mtp.models.get_siren_model(in_features=2,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)

    # Partition the model into a set of parameters, and static arguments
    init_params, static = eqx.partition(model, eqx.is_inexact_array)

    # Establish the coordinates for evaluation
    # NOTE: This could go into domain definition/ separate function
    def get_grid_coords(shape):
        Nx, Ny = shape
        coords = jnp.meshgrid(jnp.linspace(-1, 1, Nx), jnp.linspace(-1, 1, Ny))
        coords = jnp.stack(coords, axis=-1)
        coords = coords.reshape(-1, 2)
        return coords

    coords = get_grid_coords((cfg.Nx, cfg.Ny))

    # rho_init = jax.vmap(model)(coords)
    # import seaborn as sns
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(1, )

    # sns.histplot(rho_init,
    #              color='blue',
    #              label='Activation distribution',
    #              alpha=0.75,
    #              bins=30,
    #              ax=ax)
    # plt.show()

    # plot_design(rho_init.reshape(cfg.Ny, cfg.Nx))

    # Define the optimizer (common to all problems)
    optimizer = optx.OptaxMinimiser(optax.adam(1e-4), rtol=1e-5, atol=1e-5)

    def generate_design(model, coords):
        rho = hoyer_filter(jax.vmap(model)(coords))
        return rho
    
    def optimise(init_params, problem):
        @jax.jit
        def design_loss(params, args):
            static = args
            model = eqx.combine(params, static)
            rho = generate_design(model, coords)
            # NOTE: The reshaping should happen inside the loss fn
            rho = rho.reshape(cfg.Nx, cfg.Ny)
            discreteness = jnp.mean(4*rho*(1 - rho))
            compliance = solver(rho, problem) 

            return (compliance + 1) * discreteness

        sol = optx.minimise(fn=design_loss,
                            solver=optimizer,
                            y0=init_params,
                            args=static,
                            max_steps=n_iters,
                            throw=False)
        return sol.value

    mtp.logger.info(
        f"Starting optimisation with {n_iters} iterations and batch size {batch_size}."
    )

    # Time the optimisation
    t0 = time.time()
    best_params = jax.vmap(optimise, in_axes=(None, 0))(init_params, problems)
    # best_params = optimise(init_params, problems)

    # best_param = optimise(params, problem)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Optimisation time: {elapsed:.3f} seconds.")
    mtp.logger.info(
        f"Average time per iteration: {(elapsed) / (n_iters * batch_size) :.4f} seconds.",
    )

    def tree_mean(tree, axis=0):
        return jax.tree_util.tree_map(lambda g: g.mean(axis=axis), tree)

    # Evalaute the average design on a finer grid
    avg_params = tree_mean(best_params)
    fine_resolution = 10
    fine_shape = (fine_resolution * cfg.Nx, fine_resolution * cfg.Ny)
    fine_grid = get_grid_coords(fine_shape)
    avg_design = generate_design(eqx.combine(avg_params, static),
                                 fine_grid).reshape(fine_shape)

    mtp.logger.info(f"Final volume fraction: {avg_design.mean():.4f}")

    plot_design(avg_design)


if __name__ == '__main__':
    # Set up the configuration
    n_iters = 500
    batch_size = 1
    key = jax.random.PRNGKey(23)

    main(n_iters, batch_size, key)
