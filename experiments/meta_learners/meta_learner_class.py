import equinox as eqx
from equinox import AbstractClassVar
import jax.numpy as jnp
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable

import metatopia as mtp
from abc import abstractmethod

import optax
import optimistix as optx
import inspect
from metatopia.utils.tree_utils import tree_mean, tree_add_scalar_mul, tree_l2_norm
from dataset import generate_sin_tasks
import time

jax.config.update("jax_enable_x64", True)

from metatopia.learners import Reptile, MAML

###############################################################################
# Loss functions - these are all specific to the sinusoidal regression task.
###############################################################################


def mse_loss_fn(params, static, X, Y):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(X)
    return jnp.square(Y - pred).mean()


def inner_loss(model_params, args):
    static, sample = args
    X, Y = sample
    return mse_loss_fn(model_params, static, X, Y)


def outer_loss(model_params, args):
    static, sample = args
    X, Y = sample
    return mse_loss_fn(model_params, static, X, Y)


if __name__ == "__main__":

    def default_dataset_cfg():
        return mtp.DatasetConfig(batch_size=10,
                                n_points=10,
                                generator_fn=generate_sin_tasks)


    def default_learner_cfg():
        return mtp.LearnerConfig(
            inner_lr=1e-2,
            outer_lr=1e-3,
            inner_steps=32,
            outer_steps=5_000,
        )

    learner_cfg = default_learner_cfg()
    dataset_cfg = default_dataset_cfg()
    key = jr.PRNGKey(0)

    model = mtp.models.get_simple_mlp_model(key=key)

    inner_opt = optx.GradientDescent(learning_rate=learner_cfg.inner_lr,
                                     rtol=1e-12,
                                     atol=1e-12)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    task_generator = mtp.TaskGenerator(batch_size=dataset_cfg.batch_size,
                                       n_points=dataset_cfg.n_points,
                                       generator_fn=generate_sin_tasks)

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
    learned_model, losses = learner(key)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # For validation:
    
    from plot_utils import plot_meta_losses
    plot_meta_losses(losses)
