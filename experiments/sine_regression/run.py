import time
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
import optax
from dataset import sin_task_iterator
from metatopia.learners import learn
from metatopia.utils import plot_meta_losses
from plot import plot_sinusoid_validation


jax.config.update("jax_enable_x64", True)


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

    # 1. Define the learner configuration
    learner_cfg = mtp.LearnerConfig(
        inner_lr=1e-2,
        outer_lr=1e-3,
        inner_steps=10,
        outer_steps=10_000,
        batch_size=25,
    )

    validation_batch_size = 1_000
    validation_steps = learner_cfg.inner_steps

    # 2. Define the dataset iterators for training and validation
    train_task_iterator_fn = partial(
        sin_task_iterator, num_points=10, split_train_test=True
    )
    val_task_iterator_fn = partial(
        sin_task_iterator, num_points=10, split_train_test=False
    )

    # 3. Define the optimizers
    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    # 4. Define the prediction model
    model = eqx.nn.MLP(
        in_size=1, out_size=1, width_size=40, depth=2, key=jr.PRNGKey(0)
    )

    # 5. Define the filters used to distinguish shared and context params

    last_layer = lambda m: m.layers[-1]

    context_filter = jax.tree_util.tree_map(lambda _: False, model)
    context_filter = eqx.tree_at(
        last_layer,
        context_filter,
        replace=True,
    )

    shared_filter = jax.tree_util.tree_map(eqx.is_array, model)
    shared_filter = eqx.tree_at(
        last_layer,
        shared_filter,
        replace=False,
    )

    base_learner = mtp.learners.MAML(
        model=model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
    )

    learner = mtp.learners.CAVIA(
        base_learner=base_learner,
        model=model,
        context_filter=context_filter,
        shared_filter=shared_filter,
    )

    mtp.logger.info(
        f"Starting {learner.name} training loop with {learner_cfg.outer_steps} outer "
        f"and {learner_cfg.inner_steps} inner steps."
    )

    t0 = time.time()

    learned_meta_model, meta_losses = learn(
        learner=learner,
        cfg=learner_cfg,
        task_iterator_fn=train_task_iterator_fn,
        seed=1,
    )

    t1 = time.time()

    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Validation

    validation_batch = next(
        val_task_iterator_fn(batch_size=validation_batch_size, seed=1)
    )

    if learner.name == "CAVIA":
        context_params, context_static = eqx.partition(
            learned_meta_model, context_filter
        )

        context_params_init, context_static_init = eqx.partition(
            model, context_filter
        )

        adapted_params, losses_meta, metrics = learner.adapt_and_evaluate(
            context_params,
            context_static,
            validation_batch,
            validation_steps,
        )

        adapted_params_init, losses_std, metrics = learner.adapt_and_evaluate(
            context_params_init,
            context_static_init,
            validation_batch,
            validation_steps,
        )

    else:
        params, static = eqx.partition(learned_meta_model, eqx.is_array)
        params_init, static_init = eqx.partition(model, eqx.is_array)

        adapted_params, losses_meta, _ = learner.adapt_and_evaluate(
            params,
            static,
            validation_batch,
            validation_steps,
        )

        adapted_params_init, losses_std, _ = learner.adapt_and_evaluate(
            params_init,
            static_init,
            validation_batch,
            validation_steps,
        )

    @partial(jax.vmap, in_axes=(0, None, None))
    def apply_model(params, static, X):
        model = eqx.combine(params, static)
        return jax.vmap(model)(X)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)

    if learner.name == "CAVIA":
        Ys0 = apply_model(adapted_params_init, context_static_init, X)
        Ys = apply_model(adapted_params, context_static, X)
    else:
        Ys0 = apply_model(adapted_params_init, static_init, X)
        Ys = apply_model(adapted_params, static, X)

    mean_std_loss = jnp.mean(losses_std)
    mean_meta_loss = jnp.mean(losses_meta)

    mtp.logger.info(f"{'Validation loss (standard):':<30}{mean_std_loss:.4f}")
    mtp.logger.info(f"{'Validation loss (meta):':<30}{mean_meta_loss:.4f}")

    # Plots
    plot_meta_losses(meta_losses)

    plot_sinusoid_validation(
        X, Ys, Ys0, validation_batch, n_plots=4, algo_name="MAML"
    )
