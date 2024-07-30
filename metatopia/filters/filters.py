from typing import Tuple

import jax
import jax.numpy as jnp
import jax.scipy.signal as jsps
import numpy as np
import optimistix as optx


# This wrapper allows for dynamically configuring the filters
def get_hoyer_filter():
    def _hoyer_filter(design, sample, hyperparams):
        return hoyer_volume_enforcing_filter(design, sample["target_vf"])

    return _hoyer_filter


def get_cone_filter(
    domain_shape,
    r_min: float,
):
    def _cone_filter(design, sample, hyperparams):
        return cone_filter(design, domain_shape, r_min)

    return _cone_filter


def get_heaviside_filter():
    def _heaviside_filter(design, sample, hyperparams):
        return xu_heaviside_filter(design, hyperparams.beta, hyperparams.eta)

    return _heaviside_filter


def get_xu_volume_preserving_filter():
    def _xu_volume_preserving_filter(design, sample, hyperparams):
        return xu_volume_preserving_filter(
            design, hyperparams.beta, sample["target_vf"]
        )

    return _xu_volume_preserving_filter


def xu_heaviside_filter(design: jax.Array, beta: float, eta: float):
    design = (jnp.tanh(beta * eta) + jnp.tanh(beta * (design - eta))) / (
        jnp.tanh(beta * eta) + jnp.tanh(beta * (1 - eta))
    )
    return design


def cone_filter(
    design: jax.Array, domain_shape: Tuple, r_min: float
) -> jax.Array:

    # Reshape to the actual design shape
    design = design.reshape(domain_shape)

    # Prepare the filtering window
    range_ = np.arange(-np.ceil(r_min) + 1, np.ceil(r_min))
    dx, dy = np.meshgrid(range_, range_)
    window = np.maximum(0, r_min - np.sqrt(dx**2 + dy**2))

    weights = jsps.convolve(np.ones(domain_shape), window, mode="same")
    filtered_design = jsps.convolve(design, window, mode="same") / weights

    return filtered_design.ravel()


def hoyer_volume_enforcing_filter(
    design: jax.Array,
    target_vf: float,
) -> jax.Array:

    def logit(p):
        p = jnp.clip(p, 0, 1)
        return jnp.log(p) - jnp.log(1.0 - p)

    b1 = logit(target_vf) - jnp.max(design)
    b2 = logit(target_vf) - jnp.min(design)

    bounds = jnp.asarray([b1, b2])
    lb, ub = jnp.min(bounds), jnp.max(bounds)

    def transform_design(design, b):
        # Sigmoidal transform
        transformed = jax.nn.sigmoid(design + b)
        return transformed

    def volume_violation_fn(y, args):
        loss = transform_design(args, y).mean() - target_vf
        return loss

    bisection = optx.Bisection(atol=1e-5, rtol=1e-5)

    b = optx.root_find(
        fn=volume_violation_fn,
        solver=bisection,
        y0=ub,
        args=design,
        options=dict(lower=lb, upper=ub),
        max_steps=64,
        throw=False,
    )

    return transform_design(design, b.value)


def xu_volume_preserving_filter(
    design: jax.Array,
    beta: float,
    target_vf: float,
) -> jax.Array:

    lb, ub = 0, 1

    def transform_design(design, eta):
        # Sigmoidal transform
        transformed = xu_heaviside_filter(design, beta, eta)
        return transformed

    def volume_violation_fn(y, args):
        loss = transform_design(args, y).mean() - target_vf
        return loss

    bisection = optx.Bisection(atol=1e-5, rtol=1e-5)

    sol = optx.root_find(
        fn=volume_violation_fn,
        solver=bisection,
        y0=ub,
        args=design,
        options=dict(lower=lb, upper=ub),
        max_steps=64,
        throw=False,
    )

    return transform_design(design, sol.value)
