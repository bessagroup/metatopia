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
from metatopia.learners import AUTODIFF_IFT_INV_HESS_FNS
from dataset import sin_task_iterator
from hydra.utils import instantiate
from metatopia.utils import plot_meta_losses
from omegaconf import DictConfig
import optax
import matplotlib.pyplot as plt

# disable jit fof debugging
# jax.config.update("jax_disable_jit", True)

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


###############################################################################
# Loss functions
# ###############################################################################
def mse_loss_fn(params, static, sample):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(sample["x"])
    return jnp.mean((sample["y"] - pred) ** 2)


def task_loss_fn(params, static, sample, dynamic_params=None):
    del dynamic_params
    model = eqx.combine(params, static)
    loss = mse_loss_fn(params, static, sample)
    return loss, model.hyper_model['inner_lr']


def meta_loss_fn(params, static, sample, dynamic_params=None,
                 meta_params=None):
    del dynamic_params
    del meta_params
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
    use_ift=False,
    vec_invHess_fn=None,
    **ad_kwargs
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
        use_ift=use_ift,
        vec_invHess_fn=vec_invHess_fn,
        **ad_kwargs)
    # print(metrics)  # (Meta_steps, Batch, Task_steps)
    return meta_learner, meta_learned_model, meta_losses, metrics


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
        return self.inner_model.params  # TODO: This is not correct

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
    inner_model = instantiate(cfg.inner_model)  # a NN model
    h_params = cfg.hyper_params  # dict {'inner_lr': 1e-3}
    # apply a float() to the hyper-parameters -- this is necessary for the
    # hyper-parameters to be used in the optimizer
    h_params = {k: jnp.array(v) for k, v in h_params.items()}

    # B. Combine the inner model and the hyper-parameters into a single model
    base_model = BilevelContainerModel(inner_model, h_params)

    # C. Get separating filters for the inner and outer parameters
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    # D. Instantiate the meta-learner
    meta_learner_partial = instantiate(cfg.meta_learner)
    # Get the task optimizer
    task_opt = optax.inject_hyperparams(
        optimizer_dict[cfg.task_opt.name])(
        learning_rate=cfg.hyper_params['inner_lr'])

    meta_learner = meta_learner_partial(
        base_model=base_model,
        task_opt=task_opt,
        meta_loss_fn=meta_loss_fn,
        task_loss_fn=task_loss_fn,
        task_filter=task_filter,
        meta_filter=meta_filter)

    # E. Run meta-training
    # Get the required AD settings
    use_ift = cfg.autodiff_args.use_IFT
    vec_invHess_fn = AUTODIFF_IFT_INV_HESS_FNS[
        cfg.autodiff_args.vec_invHess_fn]
    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")
    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, metrics = run_meta_training(
        meta_learner,
        vec_invHess_fn=vec_invHess_fn,
        use_ift=use_ift, **cfg.autodiff_args.kwargs,
        **cfg.meta_train)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    t0 = time.time()
    # plot_meta_losses(meta_losses)
    plt.semilogy(metrics[:, 0, 0])
    plt.show()


if __name__ == "__main__":
    main()
