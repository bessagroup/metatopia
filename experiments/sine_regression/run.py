import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax
from functools import partial
import metatopia as mtp
from abc import abstractmethod

import optax
import optimistix as optx
import inspect
from metatopia.utils import plot_meta_losses
from plot import plot_sinusoid_validation
from dataset import generate_sin_tasks, generate_sinusoids
import time

jax.config.update("jax_enable_x64", True)

from metatopia.learners import learn

###############################################################################
# Loss functions - these are all specific to the sinusoidal regression task.
###############################################################################


def mse_loss_fn(params, static, sample):
    model = eqx.combine(params, static)
    X, Y = sample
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

    def default_learner_cfg():
        return mtp.LearnerConfig(
            inner_lr=1e-2,
            outer_lr=1e-3,
            inner_steps=10,
            outer_steps=5_000,
            batch_size=25,
        )

    learner_cfg = default_learner_cfg()

    validation_batch_size = 1_000
    validation_steps = learner_cfg.inner_steps

    key = jr.PRNGKey(0)
    key, val_key = jr.split(key)

    embedding_dim = 4
    model = mtp.models.MLPContext(in_features=1,
                                  out_features=1,
                                  hidden_features=40,
                                  hidden_layers=2,
                                  concatenate_context=True,
                                  embedding_dim=embedding_dim,
                                  key=jr.PRNGKey(0))

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    task_generator_fn = partial(generate_sin_tasks, num_points=10)

    learner_name = "CAVIA"
    learner_algo = mtp.learners.get_learner_by_name(learner_name)

    learner = learner_algo(model=model,
                           inner_loss_fn=inner_loss,
                           outer_loss_fn=outer_loss,
                           inner_opt=inner_opt,
                           meta_opt=meta_opt,
                           log_every_n=1000)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )
    t0 = time.time()

    meta_model, meta_losses, metrics = eqx.filter_jit(learn)(
        learner=learner,
        learner_cfg=learner_cfg,
        task_generator_fn=task_generator_fn,
        key=key)

    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Validation
    plot_meta_losses(meta_losses)

    # Note - for out of distribution tasks, we can use the exponentials
    data, labels, amp, phase = generate_sinusoids(validation_batch_size,
                                                  10,
                                                  key=key)
    validation_batch = (data, labels)

    if learner_name == "CAVIA":
        context_filter, shared_filter = learner.get_tree_filters()

        context_params, context_static = eqx.partition(meta_model,
                                                       context_filter)

        context_params_init, context_static_init = eqx.partition(
            model, context_filter)

        adapted_params_meta, loss_history, _ = learner.adapt(
            context_params, context_static, validation_batch, validation_steps)

        adapted_params_init, loss_history, _ = learner.adapt(
            context_params_init, context_static_init, validation_batch,
            validation_steps)

        @partial(jax.vmap, in_axes=(0, None, None))
        def apply_model(params, static, X):
            model = eqx.combine(params, static)
            return jax.vmap(model)(X)

        X = jnp.linspace(-5, 5, 100).reshape(-1, 1)
        Ys0 = apply_model(adapted_params_init, context_static_init, X)
        Ys = apply_model(adapted_params_meta, context_static, X)

        avg_loss_meta = learner.evaluate(adapted_params_meta, context_static,
                                         validation_batch)
        avg_loss_std = learner.evaluate(adapted_params_init,
                                        context_static_init, validation_batch)

    mtp.logger.info(f"Meta-learner average loss: {avg_loss_meta.mean():.4f}")
    mtp.logger.info(
        f"Standard learner average loss: {avg_loss_std.mean():.4f}")

    plot_sinusoid_validation(
        X,
        Ys,
        Ys0,
        amp,
        phase,
        data,
        labels,
        n_plots=5,
        algo_name=learner_name,
    )
