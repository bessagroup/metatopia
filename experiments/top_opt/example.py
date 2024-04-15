import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optimistix as optx
import optax
import time
import matplotlib.pyplot as plt
from functools import partial

from metatopia.utils import plot_designs
from typing import NamedTuple

jax.config.update("jax_enable_x64", True)

import metatopia as mtp

default_topopt_config = lambda: mtp.TopOptConfig(Nx=64,
                                                 Ny=64,
                                                 target_vf=0.1,
                                                 young=1.0,
                                                 poisson=0.3,
                                                 young_min=1e-9,
                                                 penalty=3.0,
                                                 r_min=2)


class HyperparameterState(eqx.Module):
    count: int
    # Continuation scheme
    penalty: float
    # Heaviside filter
    eta: float
    beta: float


class Result(eqx.Module):
    compliance: float
    volume: float
    loss: float


def main(n_iters: int,
         batch_size: int,
         key: jax.random.PRNGKey,
         cfg: mtp.TopOptConfig = default_topopt_config()):

    data_key, model_key = jax.random.split(key)

    domain_shape = cfg.Nx, cfg.Ny

    # Multiple problems - for use with vmap
    problems = mtp.dataset.generate_random_2D_problem_batch(batch_size,
                                                            domain_shape,
                                                            cfg.target_vf,
                                                            10.0,
                                                            min_distance=30,
                                                            key=data_key)

    # Set up filters
    hoyer_filter = mtp.filters.get_hoyer_filter(cfg)
    cone_filter = mtp.filters.get_cone_filter(cfg)
    xu_filter = partial(mtp.filters.xu_volume_enforcing_filter,
                        target_vf=cfg.target_vf)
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
    coords = mtp.utils.get_grid_coords((cfg.Nx, cfg.Ny))

    rho_ref = cfg.target_vf * jnp.ones((cfg.Nx, cfg.Ny))

    # Define the optimizer (common to all problems)
    optimizer = optax.adam(1e-4)

    # optimizer = optx.OptaxMinimiser(optax.adam(1e-4), rtol=1e-5, atol=1e-5)

    def generate_design(model, coords, hyperparams):
        rho = jax.vmap(model)(coords)
        rho = 10 * rho
        rho = cone_filter(rho)
        rho = hoyer_filter(rho)
        rho = xu_filter(rho, hyperparams.beta)
        return rho

    def update_hyperparameters(hyperparams: HyperparameterState):
        new_count = hyperparams.count + 1

        def beta_update_condition(count):
            return count % 50 == 0

        is_update = beta_update_condition(new_count)

        beta_max = 200
        update = jnp.min(jnp.array([2 * hyperparams.beta, beta_max]))

        new_beta = jax.lax.cond(is_update, lambda _: update,
                                lambda _: hyperparams.beta, None)

        return HyperparameterState(
            count=new_count,
            eta=hyperparams.eta,
            beta=new_beta,
            penalty=hyperparams.penalty,
        )

    @jax.jit
    def optimise(init_params, problem):
        compliance_ref = solver(rho_ref, problem)

        def design_loss(params, static, hyperparams):
            model = eqx.combine(params, static)
            rho = generate_design(model, coords, hyperparams)

            # NOTE: The reshaping should happen inside the solver!
            rho = rho.reshape(cfg.Nx, cfg.Ny)
            compliance = solver(rho, problem) / compliance_ref
            volume = jnp.mean(rho)
            loss = compliance

            result = Result(compliance=compliance, volume=volume, loss=loss)
            return loss, result

        opt_state = optimizer.init(init_params)
        init_hyperparams = HyperparameterState(eta=0.5,
                                               beta=0.1,
                                               count=0,
                                               penalty=3.0)

        def scan_fn(carry, x):
            params, opt_state, hyperparams = carry
            (loss,
             result), grads = jax.value_and_grad(design_loss,
                                                 has_aux=True)(params, static,
                                                               hyperparams)

            updates, opt_state = optimizer.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            hyperparams = update_hyperparameters(hyperparams)
            return (params, opt_state, hyperparams), result

        (params, opt_state, hyperparams), results = jax.lax.scan(
            scan_fn, (init_params, opt_state, init_hyperparams),
            jnp.arange(n_iters))

        return params, results, hyperparams

    mtp.logger.info(
        f"Starting optimisation with {n_iters} iterations and batch size {batch_size}."
    )

    # Time the optimisation
    t0 = time.time()
    best_params, results, hyperparams = jax.vmap(optimise,
                                                 in_axes=(None,
                                                          0))(init_params,
                                                              problems)
    # best_params = optimise(init_params, problems)

    # best_param = optimise(params, problem)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Optimisation time: {elapsed:.3f} seconds.")
    mtp.logger.info(
        f"Average time per iteration: {(elapsed) / (n_iters * batch_size) :.3f} seconds.",
    )

    final_results = jax.tree_util.tree_map(lambda x: x[:, -1], results)
    mtp.logger.info(
        f"Final compliance: {final_results.compliance}, final volume: {final_results.volume}, final loss: {final_results.loss}"
    )

    fine_resolution = 1
    fine_shape = (fine_resolution * cfg.Nx, fine_resolution * cfg.Ny)
    fine_grid = mtp.utils.get_grid_coords(fine_shape)

    def generate_design_post(params, coords, hyperparams):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(coords)
        rho = 10 * rho
        rho = cone_filter(rho)
        rho = hoyer_filter(rho)
        rho = xu_filter(rho, hyperparams.beta)
        return rho

    designs = jax.vmap(generate_design_post,
                       in_axes=(0, None, 0))(best_params, fine_grid,
                                             hyperparams)

    def plot_results(results: Result):
        fig, axs = plt.subplots(2, 1)

        for i, ax in enumerate(axs.flatten()):
            ax.plot(results.compliance[i])
            ax.plot(results.volume[i])
            ax.plot(results.loss[i])
            ax.legend(["Compliance", "Volume", "Loss"])
            ax.set_title(f"Problem {i}")

            plt.tight_layout()
        plt.show()

    plot_results(results)
    plot_designs(designs.reshape(batch_size, fine_shape[0], fine_shape[1]))


if __name__ == '__main__':
    # Set up the configuration
    n_iters = 100
    batch_size = 2
    key = jax.random.PRNGKey(2137)

    main(n_iters, batch_size, key)
