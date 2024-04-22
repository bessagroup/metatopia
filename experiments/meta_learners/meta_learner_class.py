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
from metatopia.utils import tree_mean, tree_add_scalar_mul, tree_l2_norm, plot_meta_losses, plot_sinusoid_validation
from dataset import generate_sin_tasks, generate_sinusoids
import time

jax.config.update("jax_enable_x64", True)

from metatopia.learners import Reptile, MAML

###############################################################################
# Loss functions - these are all specific to the sinusoidal regression task.
###############################################################################


def mse_loss_fn(params, static, sample):
    X, Y = sample
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(X)
    return jnp.square(Y - pred).mean()


def inner_loss(params, static, sample):
    inner_loss = mse_loss_fn(params, static, sample)
    return inner_loss, None


def outer_loss(params, static, sample):
    X, Y = sample
    outer_loss = mse_loss_fn(params, static, sample)
    return outer_loss, None


if __name__ == "__main__":

    def default_dataset_cfg():
        return mtp.DatasetConfig(batch_size=10)

    def default_learner_cfg():
        return mtp.LearnerConfig(
            inner_lr=1e-2,
            outer_lr=1e-3,
            inner_steps=2,
            outer_steps=5_000,
            batch_size=10,
        )

    learner_cfg = default_learner_cfg()
    dataset_cfg = default_dataset_cfg()

    key = jr.PRNGKey(0)

    model = mtp.models.get_simple_mlp_model(key=key)

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    task_generator_fn = partial(generate_sin_tasks, num_points=10)
    params, static = eqx.partition(model, eqx.is_inexact_array)

    learner = MAML(params=params,
                   static=static,
                   inner_loss_fn=inner_loss,
                   outer_loss_fn=outer_loss,
                   inner_opt=inner_opt,
                   task_generator_fn=task_generator_fn,
                   meta_opt=meta_opt,
                   learner_cfg=learner_cfg,
                   log_every_n=1000)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )
    t0 = time.time()
    meta_params, meta_losses, metrics = learner(key)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Validation
    plot_meta_losses(meta_losses)

    validation_batch_size = 100
    val_key = jr.PRNGKey(1)
    validation_steps = learner_cfg.inner_steps

    # Note - for out of distribution tasks, we can use the exponentials
    data, labels, amp, phase = generate_sinusoids(validation_batch_size,
                                                  10,
                                                  key=key)
    validation_batch = (data, labels)

    adapted_meta_params, _ = learner.multi_task_rollout(
        meta_params, validation_batch, validation_steps)
    adapted_init_params, _ = learner.multi_task_rollout(
        params, validation_batch, validation_steps)

    def apply_model(params, static, X):
        model = eqx.combine(params, static)
        return jax.vmap(model)(X)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)

    Ys = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_meta_params,
                                                        static, X)
    Ys0 = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_init_params,
                                                         static, X)

    # The overall performance should be judged by the performance on the
    avg_loss_meta, _ = jax.vmap(outer_loss,
                                in_axes=(0, None, 0))(adapted_meta_params,
                                                      static, validation_batch)
    avg_loss_std, _ = jax.vmap(outer_loss,
                               in_axes=(0, None, 0))(adapted_init_params,
                                                     static, validation_batch)

    mtp.logger.info(f"Meta-learner average loss: {avg_loss_meta.mean():.4f}")
    mtp.logger.info(
        f"Standard learner average loss: {avg_loss_std.mean():.4f}")

    # Visualize the results
    n_plots = 2

    plot_sinusoid_validation(
        X,
        Ys,
        Ys0,
        amp,
        phase,
        data,
        labels,
        learner_cfg.inner_steps,
        validation_steps,
        n_plots=3,
        algo_name="MAML",
    )
