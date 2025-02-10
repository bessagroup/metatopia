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
    get_xu_volume_preserving_filter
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


def get_enforce_box_constraint_fn(
    func: str = "sine",
    hoyer_filter_fn: Callable = None,
    lb: float = 0.0,
    ub: float = 1.0,
) -> Callable:
    """Enforce box constraints on parameters using various transformations,
      ensuring outputs stay within [lb, ub].

    Args:
        func (str): Transformation function.
             Options: "sine", "sigmoid", "tanh", "clip", "hoyer".
        hoyer_filter_fn (Optional[Callable]):
            Custom function for "hoyer" transformation.
        lb (float): Lower bound for the output.
        ub (float): Upper bound for the output.

    Returns:
        jnp.ndarray: Transformed parameter within bounds.

    Raises:
        ValueError: If an unsupported function is provided.
    """

    def scale_to_bounds(x: jnp.ndarray) -> jnp.ndarray:
        """Scales values from [0,1] to [lb, ub]."""
        return lb + (ub - lb) * x

    func_map = {
        "sine": lambda x: scale_to_bounds((jnp.sin(x) + 1.0) / 2.0),
        "sigmoid": lambda x: scale_to_bounds(jax.nn.sigmoid(x)),
        "tanh": lambda x: scale_to_bounds((jnp.tanh(x) + 1.0) / 2.0),
        "clip": lambda x: jnp.clip(x, lb, ub),
        "hoyer": lambda x: scale_to_bounds(hoyer_filter_fn(x)) if hoyer_filter_fn else x,
    }

    if func not in func_map:
        raise ValueError(
            f"Unsupported function '{func}'. Choose from {list(func_map.keys())}.")

    return func_map[func]


def get_design_parameterisation(domain_shape, filter_radius=2.0, target_vf=0.5,
                                box_enforce_func="sine"):
    """
    Returns the mapping from decision variables to the design space.
    """
    density_filter = get_cone_filter(domain_shape, filter_radius=filter_radius)
    hoyer_filter = get_hoyer_filter(target_vf=target_vf)
    xu_filter = get_xu_volume_preserving_filter()
    enforce_box_constr = get_enforce_box_constraint_fn(
        func=box_enforce_func,
        hoyer_filter_fn=hoyer_filter,
        lb=0.0, ub=1.0)

    def design_parameterisation(input, params, static, beta):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho = enforce_box_constr(rho)
        # rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho)  # Volume preserving
        rho = xu_filter(rho, beta=beta, target_vf=target_vf)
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
