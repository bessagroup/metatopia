"""Utilities for running bilevel TO experiments."""

import jax
import jax.numpy as jnp
from metatopia.dataset import AbstractTaskIterator
import jax.random as jr
import jax.tree as jt
from typing import Callable
import metatopia.learners as mtpl
import equinox as eqx
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,
    threshold_design,
)


class MockTaskIterator(AbstractTaskIterator):
    generator_fn: Callable
    batch_size: int
    key: jax.random.PRNGKey

    def __init__(self, sample):
        self.batch_size = 1
        self.key = jr.PRNGKey(0)
        sample = jt.map(lambda x: jnp.expand_dims(x, axis=0), sample)
        self.generator_fn = lambda batch_size, key: sample


def run_meta_training(
    meta_learner,
    meta_steps,
    task_steps,
    log_every_n,
    train_iterator_fn,
    use_ift=False,
    vec_invHess_fn=None,
    **ad_kwargs
):

    # Note: we are using the same sample for all tasks
    meta_learned_model, meta_losses, metrics = mtpl.meta_learn(
        meta_learner=meta_learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=None,
        batch_size=1,
        outer_steps=meta_steps,
        inner_steps=task_steps,
        log_every_n=log_every_n,
        use_ift=use_ift,
        vec_invHess_fn=vec_invHess_fn,
        **ad_kwargs
    )

    return meta_learner, meta_learned_model, meta_losses, metrics


def get_design_parameterisation(domain_shape, filter_radius=2.0):
    """
    Returns the mapping from decision variables to the design space.
    """
    density_filter = get_cone_filter(domain_shape, filter_radius=filter_radius)
    hoyer_filter = get_hoyer_filter()

    def design_parameterisation(input, sample, params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho, sample)  # Volume preserving
        rho = hoyer_filter(rho, sample)  # Enforce volume

        return rho.reshape(domain_shape)

    return design_parameterisation


def discreteness_measure(design):
    """Compute the discreteness measure."""
    design = design.ravel()
    vals = jax.vmap(smooth_square_fn)(design)
    numer = jnp.sum(vals * design)
    deno = jnp.sum(design)
    return numer / deno


def smooth_square_fn(x, c=1, n=40):
    """Butterworth function.

    m_e = 1 / (1 + (rho/c)^n)
    c controls the cutoff frequency
    n controls the sharpness of the transition
    """
    x = 2*x - 1
    val = 1 / (1 + (x/c)**n)
    return val
