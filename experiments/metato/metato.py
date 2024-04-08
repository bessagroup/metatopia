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

dataset_cfg = mtp.DatasetConfig(batch_size=2)

learner_cfg = mtp.LearnerConfig(
    inner_lr=1e-2,
    outer_lr=1e-3,
    inner_steps=2,
    outer_steps=10,
)

###############################################################################
# Define the optimisation procedure and losses
###############################################################################


def get_design_loss():
    hoyer_filter = mtp.filters.get_hoyer_filter(to_cfg)
    cone_filter = mtp.filters.get_cone_filter(to_cfg)

    # Set up the FEA solver
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    coords = mtpu.get_grid_coords((to_cfg.Nx, to_cfg.Ny))

    # TODO: Reference compliance
    def generate_design(model, coords):
        rho = jax.vmap(model)(coords)
        rho = cone_filter(rho)
        rho = hoyer_filter(rho)
        return rho

    def design_loss(params, args):
        static, problem = args
        model = eqx.combine(params, static)
        rho = generate_design(model, coords)

        # NOTE: The reshaping should happen inside the solver!
        rho = rho.reshape(to_cfg.Nx, to_cfg.Ny)
        compliance = solver(rho, problem)

        return compliance

    return design_loss


###############################################################################
# Main body
###############################################################################
def main(key: jr.PRNGKey):
    # Split the key
    model_key, data_key = jr.split(key, 2)

    # Define the optimizers
    inner_opt = optx.GradientDescent(learning_rate=learner_cfg.inner_lr,
                                     rtol=1e-12,
                                     atol=1e-12)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    domain = mtp.Domain(shape=(to_cfg.Nx, to_cfg.Ny))

    generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain=domain, target_vf=to_cfg.target_vf, p_edge=10.0)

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

    learner = Reptile(model=model,
                      inner_loss_fn=inner_loss,
                      outer_loss_fn=outer_loss,
                      inner_opt=inner_opt,
                      task_generator=task_generator,
                      meta_opt=meta_opt,
                      learner_cfg=learner_cfg)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )

    t0 = time.time()

    # The data key is passed to the learner to generate tasks
    learned_model, meta_losses = learner(data_key)

    elapsed = time.time() - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # For validation:
    mtpu.plot_meta_losses(meta_losses)


if __name__ == "__main__":
    key = jr.PRNGKey(0)
    main(key)
