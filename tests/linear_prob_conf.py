"""Common fixtures for tests.

1. A simple linear model for testing purposes.
2. Boilerplate Meta-learning code.
"""
import pytest

import jax
import jax.numpy as jnp
import equinox as eqx
import metatopia.learners as mtpl
from functools import partial
from typing import Callable, Tuple
import metatopia as mtp
from metatopia.dataset.sine import sin_task_iterator
from metatopia.learners.bilevel import AbstractBilevelOpt
import optax
from jaxtyping import PyTree
from hydra.utils import instantiate
from functools import partial

# Linear model


class LinearTestModel(eqx.Module):
    """
    Simple linear model for testing purposes.
    y = awx,
    where a is a hyperparameter.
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


class test_BLO_IFT(AbstractBilevelOpt):
    """For testing purposes only.

    Assumes a particular structure of the model.
    See tests/test_IFT_grads.py for more details.
    """
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree
    outer_filter: PyTree
    name: str = "testIFT"

    def setup_inner_opt_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        # Insert hyper-param value into inner model
        model = eqx.tree_at(lambda x: x.inner_model.a, model,
                            jnp.array([meta_params.hyper_model['a']]))
        task_params, task_static = eqx.partition(model, self.inner_filter)
        # Initialize task_opt_state
        task_opt_state = self.inner_opt.init(task_params)
        return task_params, task_static, task_opt_state, {}

    def inner_opt_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params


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
        **ad_kwargs
    )
    # print(metrics)  # (Meta_steps, Batch, Task_steps)
    return meta_learner, meta_learned_model, meta_losses, metrics


def get_meta_learner_comps(cfg):
    # A. Make a container "base" model that contains both the inner and outer
    #    parameters.
    inner_model = LinearTestModel(jax.random.PRNGKey(0))
    h_params = cfg.hyper_params
    h_params = {k: jnp.array([v]) for k, v in h_params.items()}
    # B. Combine the inner model and the hyper-parameters into a single model
    base_model = BilevelContainerModel(inner_model, h_params)
    # C. Get separating filters for the inner and outer parameters
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    # D. Instantiate the meta-learner
    optim = instantiate(cfg.opt)
    meta_learner_without_loss_fns = partial(test_BLO_IFT,
                                            base_model=base_model,
                                            inner_filter=task_filter,
                                            outer_filter=meta_filter,
                                            inner_opt=optim,
                                            outer_opt=optim)
    # get the training and test batches
    train_iterator_fn, validation_iterator_fn = get_meta_train_iterators(
        cfg.meta_train.seed, cfg.meta_train.num_points)
    train_iterator = train_iterator_fn(batch_size=cfg.meta_train.batch_size)
    validation_iterator = validation_iterator_fn(
        batch_size=cfg.meta_train.batch_size)
    train_batch = mtp.dataset.get_next(train_iterator)
    validation_batch = mtp.dataset.get_next(validation_iterator)
    return meta_learner_without_loss_fns, train_batch, validation_batch
