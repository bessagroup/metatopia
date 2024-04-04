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
                                                 target_vf=0.3,
                                                 young=1.0,
                                                 poisson=0.3,
                                                 young_min=1e-9,
                                                 penalty=3.0)

def main(n_iters: int,
         batch_size: int,
         cfg: mtp.TopOptConfig = default_topopt_config()):
    # Problem setup
    key = jax.random.PRNGKey(42)
    domain = mtp.Domain(shape=(cfg.Ny, cfg.Nx))

    # Single problem
    problem = mtp.problems.generate_random_2D_problem(domain, cfg.target_vf,
                                                      10.0, key)

    # Multiple problems - for use with vmap
    problems = mtp.problems.generate_random_2D_problem_batch(
        batch_size, domain, cfg.target_vf, 10.0, key)

    # Hoyer filter
    hoyer_filter = mtp.filters.get_hoyer_filter(cfg)

    # Set up the FEA solver
    loss_getter = mtp.solver.setup_problem_solver_cvxopt(cfg)

    # Set up the model for generating the design field
    model = mtp.models.Siren(in_features=2,
                             hidden_features=128,
                             hidden_layers=4,
                             out_features=1,
                             outermost_linear=True,
                             omega_0=5.0)

    # Partition the model into a set of parameters, and static arguments
    init_params, static = eqx.partition(model, eqx.is_inexact_array)

    # Establish the coordinates for evaluation
    # NOTE: This could go into domain definition/ separate function
    coords = jnp.meshgrid(jnp.linspace(0, 1, cfg.Nx),
                          jnp.linspace(0, 1, cfg.Ny))
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    # Define the optimizer (common to all problems)
    optimizer = optx.OptaxMinimiser(optax.adam(1e-4),
                                    rtol=1e-5,
                                    atol=1e-5)
                                    
    def generate_design(model):
        rho = jax.vmap(model)(coords)
        rho = rho.reshape((cfg.Ny, cfg.Nx))
        rho = hoyer_filter(rho)
        return rho
    
    def optimise(init_params, problem):
        # NOTE [Igor]: If we manage to the loss_fn outside of this loop, we can
        # make the vmapped evaluation super quick
        # for 100 iters, and batch size 5, outside would take 0.018s, inside 0.068s - huge difference! 
        loss_fn = loss_getter(problem)

        def design_loss(params, args):
            static = args
            model = eqx.combine(params, static)
            rho = generate_design(model)
            return loss_fn(rho)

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
    best_params = jax.vmap(optimise, in_axes = (None, 0))(init_params, problems)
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
    
    # Let's see what average parameters look like
    avg_params = tree_mean(best_params)
    avg_design = generate_design(eqx.combine(avg_params, static))

    # best_design = generate_design(eqx.combine(best_param, static))

    # Plot the final design
    plot_design(avg_design)


if __name__ == '__main__':
    # Set up the configuration
    n_iters = 100
    batch_size = 5

    main(n_iters, batch_size)
