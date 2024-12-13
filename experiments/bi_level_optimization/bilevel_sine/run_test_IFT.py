"""Test helper functions used for IFT-based gradient computation.

Let us consider a 1D problem.

Model: y = awx
Loss: L = (y - y_true)^2
Outer Loss: L_outer = L(w*, a) + a^2

Calculate the required partial gradients:
1. dL_outer / da = 2a [direct gradient]
2. dL_outer / dW* = 2ax(y - y_true)
3. d2_L / dw^2 = 2a^2 * x^2 [Hessian]
4. dL / da = 2wx(y - y_true)
5. d2_L / dwda =  4aw.x^2 - 2xy_true


# TODO:
1. No need for container model. Just use the inner model + a field called hyper_model.

"""
import jax
import jax.numpy as jnp
import equinox as eqx
import metatopia.learners as mtpl
import time
from functools import partial
from typing import Callable, Tuple
import hydra
import metatopia as mtp
from dataset import sin_task_iterator
from hydra.utils import instantiate
from omegaconf import DictConfig
import optax
import matplotlib.pyplot as plt

# disable jit fof debugging
jax.config.update("jax_disable_jit", True)
jax.config.update("jax_enable_x64", True)

optimizer_dict = {
    "adam": optax.adam,
    "sgd": optax.sgd,
    "rmsprop": optax.rmsprop,
}

# Linear model


class LinearTestModel(eqx.Module):
    """
    Simple linear model for testing purposes.
    y = awx
    """
    w: jnp.array
    a: jnp.array

    def __init__(self, key: jax.random.PRNGKey,
                 h_param: float = 20.0):
        weight = jax.random.normal(key, (1, 1))
        self.a = jnp.array([h_param])
        self.w = weight

    def __call__(self, x):
        return self.a * self.w * x

# Container class


class BilevelContainerModel(eqx.Module):
    inner_model: eqx.Module
    hyper_model: dict

    def __init__(
            self,
            inner_model: eqx.Module,
            hyper_model: dict = None):
        self.inner_model = inner_model
        self.hyper_model = hyper_model

    def __call__(self, x):
        return self.inner_model(x)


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


def task_loss_fn(params, static, sample):
    model = eqx.combine(params, static)
    loss = mse_loss_fn(params, static, sample)
    return loss, model.hyper_model['a']


def meta_loss_fn(params, static, sample):
    mse_loss_at_inner_opt = mse_loss_fn(params, static, sample)
    model = eqx.combine(params, static)
    loss = mse_loss_at_inner_opt + model.hyper_model['a']**2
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
    # print(metrics)  # (Meta_steps, Batch, Task_steps)
    return meta_learner, meta_learned_model, meta_losses, metrics

###############################################################################
# Main script
###############################################################################


@hydra.main(version_base=None, config_path="conf", config_name="conf_test")
def main(cfg: DictConfig) -> None:
    # A. Make a container "base" model that contains both the inner and outer
    #    parameters.
    inner_model = LinearTestModel(jax.random.PRNGKey(0))
    h_params = cfg.hyper_params  # dict {'inner_lr': 1e-3}
    h_params = {k: jnp.array([v]) for k, v in h_params.items()}

    # B. Combine the inner model and the hyper-parameters into a single model
    base_model = BilevelContainerModel(inner_model, h_params)

    # C. Get separating filters for the inner and outer parameters
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    # D. Instantiate the meta-learner
    meta_learner_partial = instantiate(cfg.meta_learner)

    meta_learner = meta_learner_partial(
        base_model=base_model,
        meta_loss_fn=meta_loss_fn,
        task_loss_fn=task_loss_fn,
        task_filter=task_filter,
        meta_filter=meta_filter)

    # E. Run meta-training
    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")
    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, metrics = run_meta_training(
        meta_learner, **cfg.meta_train)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    t0 = time.time()
    # plot_meta_losses(meta_losses)
    plt.semilogy(metrics[:, 0, 0])
    plt.show()


if __name__ == "__main__":
    main()
