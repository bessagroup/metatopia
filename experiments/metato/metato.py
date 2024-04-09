import equinox as eqx
from equinox import AbstractClassVar
import jax.numpy as jnp
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable

import metatopia as mtp
import metatopia.utils as mtpu

import optax
import optimistix as optx

from functools import partial

import time

jax.config.update("jax_enable_x64", True)

from metatopia.learners import Reptile, MAML

###############################################################################
# Configuration
###############################################################################
to_cfg = mtp.TopOptConfig(Nx=64,
                          Ny=64,
                          target_vf=0.1,
                          young=1.0,
                          poisson=0.3,
                          young_min=1e-9,
                          penalty=3.0,
                          r_min=2)

dataset_cfg = mtp.DatasetConfig(batch_size=1)

learner_cfg = mtp.LearnerConfig(
    inner_lr=1e-5,
    outer_lr=1e-6,
    inner_steps=32,
    outer_steps=100,
)

###############################################################################
# Define the optimisation procedure and losses
###############################################################################

hoyer_filter = mtp.filters.get_hoyer_filter(to_cfg)
cone_filter = mtp.filters.get_cone_filter(to_cfg)


def generate_design(params, static, coords):
    model = eqx.combine(params, static)
    rho = jax.vmap(model)(coords)
    rho = cone_filter(rho)
    rho = hoyer_filter(rho)
    return rho


def get_design_loss():
    # Set up the FEA solver
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    coords = mtpu.get_grid_coords((to_cfg.Nx, to_cfg.Ny))

    @jax.jit
    def design_loss(params, args):
        static, sample = args
        problem = sample
        rho = generate_design(params, static, coords)
        # NOTE: The reshaping should happen inside the solver!
        rho = rho.reshape(to_cfg.Nx, to_cfg.Ny)
        rho_ref = jnp.ones_like(rho) * to_cfg.target_vf

        compliance_ref = solver(rho_ref, problem)
        compliance = solver(rho, problem)

        return compliance / compliance_ref

    return design_loss


###############################################################################
# Main body
###############################################################################
def main(key: jr.PRNGKey):
    # Split the key
    model_key, data_key = jr.split(key, 2)

    # Define the optimizers
    inner_opt = optx.GradientDescent(
        learner_cfg.inner_lr,
        1e-8,
        1e-8,
    )
    meta_opt = optax.adam(learner_cfg.outer_lr)

    domain = mtp.Domain(shape=(to_cfg.Nx, to_cfg.Ny))

    generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain=domain, target_vf=to_cfg.target_vf, p_edge=10.0, min_distance=5)
    task_generator = mtp.TaskGenerator(batch_size=dataset_cfg.batch_size,
                                       generator_fn=generator_fn)

    inner_loss = outer_loss = get_design_loss()

    model = mtp.models.get_siren_model(in_features=2,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)

    # Split the model into parameters and static arguments
    params, static = eqx.partition(model, eqx.is_inexact_array)

    learner = Reptile(model=model,
                      inner_loss_fn=inner_loss,
                      outer_loss_fn=outer_loss,
                      inner_opt=inner_opt,
                      task_generator=task_generator,
                      meta_opt=meta_opt,
                      learner_cfg=learner_cfg,
                      log_every_n=1)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )

    t0 = time.time()

    # The data key is passed to the learner to generate tasks
    meta_params, meta_losses = learner(data_key)

    elapsed = time.time() - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Get some new designs and adapt them
    key = jr.PRNGKey(2)
    validation_batch, _ = task_generator(key=key)

    # Get the adapted parameters
    adapted_params = learner.multi_task_rollout(meta_params, validation_batch)

    coords = mtpu.get_grid_coords((to_cfg.Nx, to_cfg.Ny))
    final_designs = jax.vmap(generate_design,
                             in_axes=(0, None, None))(adapted_params, static,
                                                      coords)

    # Plot validation designs
    mtpu.plot_designs(
        final_designs.reshape(dataset_cfg.batch_size, to_cfg.Nx, to_cfg.Ny))
    mtpu.plot_meta_losses(meta_losses)


if __name__ == "__main__":
    key = jr.PRNGKey(1)
    main(key)
