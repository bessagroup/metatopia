import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import time
import matplotlib.pyplot as plt

import metatopia as mtp
from typing import NamedTuple

jax.config.update("jax_enable_x64", True)

default_topopt_config = lambda: mtp.TopOptConfig(Nx=64,
                                                 Ny=64,
                                                 target_vf=0.5,
                                                 young=1.0,
                                                 poisson=0.3,
                                                 young_min=1e-9,
                                                 penalty=3.0)


def main(cfg: mtp.TopOptConfig = default_topopt_config()):
    # Problem setup
    problem = mtp.problems.mbb_beam(Nx=cfg.Nx,
                                    Ny=cfg.Ny,
                                    target_vf=cfg.target_vf)
    # Hoyer filter
    hoyer_filter = mtp.filters.get_hoyer_filter(cfg)

    # Set up the FEA solver
    loss_getter = mtp.solver.setup_problem_solver_cvxopt(cfg)

    # Get the loss function for the problem at hand
    loss_fn = loss_getter(problem)

    # Reference solve
    init_guess = cfg.target_vf * jnp.ones((cfg.Ny, cfg.Nx))
    loss_0 = loss_fn(init_guess)

    mtp.logger.info(f"Reference compliance: {loss_0:.3f}")

    # Set up the model for generating the design field
    model = mtp.models.Siren(in_features=2,
                             hidden_features=256,
                             hidden_layers=3,
                             out_features=1,
                             outermost_linear=True,
                             omega_0=5.0)
    # Partition the model into a set of parameters, and static arguments
    params, static = eqx.partition(model, eqx.is_inexact_array)

    # Establish the coordinates for evaluation
    coords = jnp.meshgrid(jnp.linspace(0, 1, cfg.Nx),
                          jnp.linspace(0, 1, cfg.Ny))
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    def generate_design(model):
        rho = jax.vmap(model)(coords)
        rho = rho.reshape((cfg.Ny, cfg.Nx))
        rho = hoyer_filter(rho)
        return rho
    
    rho_one = generate_design(model)
    print(rho_one)

    plt.imshow(rho_one)
    plt.show()


if __name__ == '__main__':
    main()

    # cfg = default_topopt_config()

    # problem = mbb_beam(width=Nx, height=Ny, density=target_vf)

    # # Get the filters for the problem
    # hoyer_filter = get_filters(filter_args)

    # # Create a filter
    # def apply_filters(rho):
    #     return hoyer_filter(rho)

    # # loss_fn =  get_loss_fn(forces, normals)
    # # c = loss_fn(rho)

    # # loss_fn = to_solver.get_loss(problem.forces.flatten(),
    # #                              problem.normals.flatten())
    # forces = problem.forces.flatten()
    # normals = problem.normals.flatten()

    # loss_fn = loss_getter(problem.forces.flatten(),
    #                       problem.normals.flatten())

    # loss_fn_jit = eqx.filter_jit(loss_fn)

    # n_problems = 10

    # def pipeline_fn(key):
    #     key, subkey = jax.random.split(key)
    #     rho = jax.random.uniform(subkey, shape=(Ny, Nx), dtype=jnp.float64)
    #     loss = loss_fn_jit(rho)
    #     return loss

    # key = jax.random.PRNGKey(0)
    # def loop_timer(): return jax.block_until_ready(pipeline_fn(key))

    # import optimistix as optx
    # import optax

    # # Perform an initial solve
    # init_guess = target_vf * jnp.ones((Ny, Nx))
    # loss_0 = loss_fn_jit(init_guess)

    # model = Siren(in_features=2,
    #               hidden_features=256,
    #               hidden_layers=3,
    #               out_features=1,
    #               outermost_linear=True,
    #               omega_0=5.0)

    # # Partition the model into a set of parameters, and static arguments
    # params, static = eqx.partition(model, eqx.is_array)

    # # Establish the coordinates for evaluation
    # coords = jnp.meshgrid(jnp.linspace(0, 1, Nx), jnp.linspace(0, 1, Ny))
    # coords = jnp.stack(coords, axis=-1)
    # coords = coords.reshape(-1, 2)

    # def apply_model(model):
    #     rho = jax.vmap(model)(coords)
    #     rho = rho.reshape((Nx, Ny))
    #     rho = hoyer_filter(rho)
    #     return rho

    # # @jax.jit(backend="cpu")
    # def compute_loss(params, args):
    #     static = args[0]
    #     model = eqx.combine(params, static)
    #     rho = apply_model(model)
    #     loss = loss_fn_jit(rho)
    #     return loss / loss_0

    # compute_loss_jit = jax.jit(compute_loss, backend="cpu")

    # optimizer = optx.OptaxMinimiser(optax.adam(1e-4),
    #                                 rtol=1e-5,
    #                                 atol=1e-5,
    #                                 verbose=frozenset({"step", "loss"}))
    # t1 = time.time()
    # best_params = optx.minimise(fn=compute_loss,
    #                             solver=optimizer,
    #                             y0=params,
    #                             args=(static, ),
    #                             max_steps=100,
    #                             throw=False)

    # t2 = time.time()
    # print("Total time:", t2 - t0)
    # print("Optimisation time:", t2 - t1)
    # print("Avg per iteration:", (t2 - t1) / 100)

    # best_model = eqx.combine(best_params.value, static)

    # # Best is the optimised model
    # rho_best = apply_model(best_model)

    # fig, ax = plt.subplots()
    # cax = ax.imshow(rho_best, vmin=0.0, vmax=1.0)
    # fig.colorbar(cax, ax=ax)

    # print("Constraint violation:", hoyer_filter(rho_best).mean() - target_vf)

    # plt.show()
