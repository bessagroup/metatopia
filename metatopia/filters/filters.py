from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

import jax.scipy.signal as jsps
import optimistix as optx
from typing import Tuple


def get_hoyer_filter(cfg):
    # Adjusts the filter to the TopOptConfig
    return partial(hoyer_volume_enforcing_filter, target_vf=cfg.target_vf)


def get_xu_filter(cfg):
    return partial(xu_heaviside_filter, beta=cfg.beta, eta=cfg.eta)


def get_cone_filter(cfg):
    return partial(cone_filter, shape=(cfg.Nx, cfg.Ny), r_min=cfg.r_min)


def xu_heaviside_filter(design: jax.Array, beta: float, eta: float):
    design = (jnp.tanh(beta * eta) + jnp.tanh(beta * (design - eta))) / (
        jnp.tanh(beta * eta) + jnp.tanh(beta * (1 - eta)))
    return design


def cone_filter(design: jax.Array, shape: Tuple, r_min: float) -> jax.Array:

    # Reshape to the actual design shape
    design = design.reshape(shape)

    # Prepare the filtering window
    range_ = np.arange(-np.ceil(r_min) + 1, np.ceil(r_min))
    dx, dy = np.meshgrid(range_, range_)
    window = np.maximum(0, r_min - np.sqrt(dx**2 + dy**2))

    weights = jsps.convolve(np.ones(shape), window, mode="same")
    filtered_design = jsps.convolve(design, window, mode="same") / weights

    return filtered_design.ravel()


def hoyer_volume_enforcing_filter(
    design: jax.Array,
    target_vf: float,
) -> jax.Array:
    # NOTE: Heuristic bounds seem to perform very well here but should
    # be investigated further

    def logit(p):
        p = jnp.clip(p, 0, 1)
        return jnp.log(p) - jnp.log(1.0 - p)

    b1 = logit(target_vf) - jnp.max(design)
    b2 = logit(target_vf) - jnp.min(design)

    bounds = jnp.asarray([b1, b2])
    lb, ub = jnp.min(bounds), jnp.max(bounds)

    # NOTE [Igor]: Heuristic bounds worked very well for me here
    # TODO [Igor]: Need to handle masking better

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


def xu_volume_enforcing_filter(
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
