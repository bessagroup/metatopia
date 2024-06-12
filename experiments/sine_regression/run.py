import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax
from functools import partial
import metatopia as mtp
from abc import abstractmethod

import optax

from metatopia.utils import plot_meta_losses
from plot import plot_sinusoid_validation
from dataset import sin_task_iterator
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
    return jnp.mean((Y - pred) ** 2)


def inner_loss(params, static, sample):
    inner_loss = mse_loss_fn(params, static, sample)
    return inner_loss, None


def outer_loss(params, static, sample):
    outer_loss = mse_loss_fn(params, static, sample)
    return outer_loss, None


if __name__ == "__main__":

    def default_learner_cfg():
        # Same as in https://arxiv.org/abs/1703.03400
        return mtp.LearnerConfig(
            inner_lr=1e-2,
            outer_lr=1e-3,
            inner_steps=5,
            outer_steps=100,
            batch_size=25,
        )

    learner_cfg = default_learner_cfg()

    validation_batch_size = 1_000
    validation_steps = learner_cfg.inner_steps

    key = jr.PRNGKey(1)
    key, val_key = jr.split(key)

    embedding_dim = 4

    model = eqx.nn.MLP(
        in_size=1, out_size=1, width_size=40, depth=2, key=jr.PRNGKey(0)
    )

    meta_model = mtp.learners.SimpleMetaModel(model=model)

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    task_iterator_fn = partial(sin_task_iterator, num_points=10)

    mtp.logger.info(
        f"Starting a MAML training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )

    learner = mtp.learners.MAML(
        meta_model=meta_model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
    )

    t0 = time.time()
    learned_meta_model, meta_losses = learn(
        learner=learner,
        cfg=learner_cfg,
        task_iterator_fn=task_iterator_fn,
        seed=1,
    )
    t1 = time.time()

    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Validation
    validation_batch = next(
        task_iterator_fn(batch_size=validation_batch_size, seed=1)
    )

    params, static = learned_meta_model.partition()
    params_init, static_init = meta_model.partition()

    adapted_params, inner_losses, metrics = learner.adapt(
        params, static, validation_batch["train"], validation_steps
    )

    adapted_params_init, inner_losses_init, metrics_init = learner.adapt(
        params_init, static_init, validation_batch["train"], validation_steps
    )

    @partial(jax.vmap, in_axes=(0, None, None))
    def apply_model(params, static, X):
        model = eqx.combine(params, static)
        return jax.vmap(model)(X)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)
    Ys0 = apply_model(adapted_params_init, static_init, X)
    Ys = apply_model(adapted_params, static, X)

    avg_loss_meta, _ = learner.evaluate(
        adapted_params, static, validation_batch["train"]
    )
    avg_loss_std, _ = learner.evaluate(
        adapted_params_init, static_init, validation_batch["train"]
    )

    mtp.logger.info(f"Meta-learner average loss: {avg_loss_meta.mean():.4f}")
    mtp.logger.info(
        f"Standard learner average loss: {avg_loss_std.mean():.4f}"
    )

    # Plots
    plot_meta_losses(meta_losses)

    plot_sinusoid_validation(
        X,
        Ys,
        Ys0,
        validation_batch,
        n_plots=5,
        algo_name="MAML",
    )
