"""Perform a simple bilevel optimization experiment.

Make it single task.

inner loop:
    - Perform SGD on an MLP to reconstruct a sinusoid.
    - Inner parameters - MLP weights and biases.
    - Inner loss - MSE loss.

outer loop:
    - Perform adam on the learning rate of the inner loop.
    - Outer parameters - learning rate.
    - Outer loss - MSE loss.
"""
import time
from functools import partial
from typing import Callable, Tuple
import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import metatopia as mtp
import metatopia.learners as mtpl
from dataset import sin_task_iterator
from hydra.utils import instantiate
from metatopia.utils import plot_meta_losses
from omegaconf import DictConfig
from plot import plot_sinusoids
import optax


jax.config.update("jax_enable_x64", True)

optimizer_dict = {
    "adam": optax.adam,
    "sgd": optax.sgd,
    "rmsprop": optax.rmsprop,
}

###############################################################################
# Data iterators
###############################################################################
def get_meta_train_iterators(
    seed: int, num_points: int
) -> Tuple[Callable, Callable]:
    # [NOTE] Using the same seed for both train and validation iterators
    # but different splits
    train_iterator_fn = partial(
        sin_task_iterator, num_points=num_points, seed=seed, split="train"
    )
    validation_iterator_fn = partial(
        sin_task_iterator,
        num_points=num_points,
        seed=seed,
        split="val",
    )
    return train_iterator_fn, validation_iterator_fn


def get_meta_test_iterator(seed: int, num_points: int) -> Callable:
    test_iterator_fn = partial(
        sin_task_iterator, num_points=num_points, seed=seed, split="val"
    )
    return test_iterator_fn


###############################################################################
# Loss functions
# ###############################################################################
def mse_loss_fn(params, static, sample):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(sample["x"])
    return jnp.mean((sample["y"] - pred) ** 2)


def task_loss_fn(params, static, sample):
    loss = mse_loss_fn(params, static, sample)
    return loss, None


def meta_loss_fn(params, static, sample):
    loss = mse_loss_fn(params, static, sample)
    return loss, None


###############################################################################
# Training
###############################################################################


def run_meta_training(
    meta_learner,
    batch_size,
    meta_steps,
    task_steps,
    log_every_n,
    num_points,
    seed,
):
    train_iterator_fn, validation_iterator_fn = get_meta_train_iterators(
                                                    seed, num_points)
    meta_learned_model, meta_losses, metrics = mtpl.meta_learn(
        meta_learner=meta_learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=validation_iterator_fn,
        batch_size=batch_size,
        meta_steps=meta_steps,
        task_steps=task_steps,
        log_every_n=log_every_n,
    )

    return meta_learner, meta_learned_model, meta_losses, metrics


###############################################################################
# Validation
###############################################################################
def run_meta_testing(
    meta_learner,
    base_model,
    meta_learned_model,
    plot_results: bool = False,
    *,
    meta_test_batch,
    task_steps,
):

    mtp.logger.info(f"Running meta-testing with {task_steps} steps.")

    params_mtl, static_mtl = eqx.partition(
        meta_learned_model, meta_learner.task_filter
    )
    params_std, static_std = eqx.partition(
        base_model, meta_learner.task_filter
    )

    adapted_params_mtl, _, _ = meta_learner.adapt(
        params_mtl, static_mtl, meta_test_batch, task_steps
    )

    adapted_params_std, _, _ = meta_learner.adapt(
        params_std, static_std, meta_test_batch, task_steps
    )

    @partial(jax.vmap, in_axes=(0, None, None))
    def apply_model(params, static, X):
        model = eqx.combine(params, static)
        return jax.vmap(model)(X)

    #  We measure the performance across 100 points
    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)

    Ys0 = apply_model(adapted_params_std, static_std, X)
    Ys = apply_model(adapted_params_mtl, static_mtl, X)

    def get_gt_sinusoid(amp, phase, X):
        return amp * jnp.sin(X + phase)

    gt = jax.vmap(get_gt_sinusoid, in_axes=(0, 0, None))(
        meta_test_batch["amp"], meta_test_batch["phase"], X
    )

    # gt: Float[Array, "num_tasks num_points 1"]
    mean_loss_mtl = jnp.mean((Ys - gt) ** 2)
    mean_loss_std = jnp.mean((Ys0 - gt) ** 2)

    mtp.logger.info(f"{'Test loss (standard):':<35}{mean_loss_std:.4f}")
    mtp.logger.info(f"{'Test loss (meta):':<35}{mean_loss_mtl:.4f}")

    if plot_results:
        algo_name = f"{meta_learner.name}"
        plot_sinusoids(
            X,
            Ys,
            Ys0,
            meta_test_batch,
            n_plots=3,
            algo_name=algo_name,
            n_steps=task_steps,
        )
    return None


# Container class
class BilevelContainerModel(eqx.Module):
    """
    A hypernetwork which generates the weights for a target model using a simple
    MLP model.
    """

    inner_model: eqx.Module
    hyper_model: dict

    def __init__(
        self,
        inner_model: eqx.Module,
        hyper_model: dict = None):
        self.inner_model = inner_model
        self.hyper_model = hyper_model

    @property
    def params(self):
        return self.inner_model.params
    
    @property
    def hyper_params(self):
        return self.hyper_model
    
    def __call__(self, x):
        return self.inner_model(x)

   
###############################################################################
# Main script
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # A. Make a container "base" model that contains both the inner and outer
    #    parameters.
    inner_model = instantiate(cfg.inner_model)  # SIREN
    h_params = cfg.hyper_params  # dict {'inner_lr': 1e-3}
    # apply a float() to the hyper-parameters -- this is necessary for the
    # hyper-parameters to be used in the optimizer
    h_params = {k: float(v) for k, v in h_params.items()}

    # B. Combine the inner model and the hyper-parameters into a single model
    base_model = BilevelContainerModel(inner_model, h_params)

    # C. Get separating filters for the inner and outer parameters
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    # D. Instantiate the meta-learner
    meta_learner_partial = instantiate(cfg.meta_learner)
    # Get the task optimizer
    task_opt = optax.inject_hyperparams(
        optimizer_dict[cfg.task_opt.name])(learning_rate=cfg.hyper_params['inner_lr']) 
    
    meta_learner = meta_learner_partial(
                    base_model=base_model,
                    task_opt=task_opt,
                    meta_loss_fn=meta_loss_fn,
                    task_loss_fn=task_loss_fn,
                    task_filter=task_filter,
                    meta_filter=meta_filter)
    
    # E. Run meta-training
    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")
    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, _ = run_meta_training(
        meta_learner, **cfg.meta_train)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    t0 = time.time()

    meta_test_iterator = get_meta_test_iterator(
        cfg.meta_test.seed, cfg.meta_test.num_points
    )(cfg.meta_test.batch_size)

    meta_test_batch = mtp.dataset.get_next(meta_test_iterator)

    for test_steps in [1, 5, 10]:
        run_meta_testing(
            meta_learner,
            base_model,
            meta_learned_model,
            plot_results=True,
            task_steps=test_steps,
            meta_test_batch=meta_test_batch,
        )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Testing completed in {elapsed:.3f} seconds.")

    plot_meta_losses(meta_losses)


if __name__ == "__main__":
    main()
