import equinox as eqx
from equinox import AbstractClassVar
import jax.numpy as jnp
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable
from functools import partial
import metatopia as mtp
from abc import abstractmethod

import optax
import optimistix as optx
import inspect
from metatopia.utils import tree_mean, tree_add_scalar_mul, tree_l2_norm, plot_meta_losses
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
        return mtp.DatasetConfig(batch_size=10)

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
                                       generator_fn=partial(generate_sin_tasks,
                                                            num_points=10))
    params, static = eqx.partition(model, eqx.is_inexact_array)
    learner = Reptile(params=params,
                      static=static,
                      inner_loss_fn=inner_loss,
                      outer_loss_fn=outer_loss,
                      inner_opt=inner_opt,
                      task_generator=task_generator,
                      meta_opt=meta_opt,
                      learner_cfg=learner_cfg,
                      log_every_n=10)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )
    t0 = time.time()
    meta_params, meta_losses = learner(key)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # For validation:
    plot_meta_losses(meta_losses)
    
