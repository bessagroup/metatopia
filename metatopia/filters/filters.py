from typing import Tuple

import jax
import jax.numpy as jnp
import jax.scipy.signal as jsps
import numpy as np
import optimistix as optx


# This wrapper allows for dynamically configuring the filters
def get_hoyer_filter(target_vf: float):
    def _hoyer_filter(design):
        return hoyer_volume_enforcing_filter(design, target_vf)

    return _hoyer_filter


def get_cone_filter(
    domain_shape,
    filter_radius: float,
):
    def _cone_filter(design):
        return cone_filter(design, domain_shape, filter_radius)

    return _cone_filter


def get_xu_volume_preserving_filter():
    def _xu_volume_preserving_filter(design, beta, target_vf=None):
        return xu_volume_preserving_filter(design, beta, target_vf)

    return _xu_volume_preserving_filter


def cone_filter(design: jax.Array, domain_shape: Tuple,
                r_min: float) -> jax.Array:
    """Cone filter for density-based topology optimization.

    Assumes that the design is either
    1. An array of shape (Ny*Nx, 1), which logically represents a 2D design
       such that the first element is the bottom-left corner of the design
       and progresses row-wise till the top-right corner.
    2. An array of shape (Ny, Nx), which logically represents a 2D design.
    """
    # Reshape to the actual design shape
    design = np.flip(design.reshape(domain_shape), axis=0)
    # Prepare the filtering window
    range_ = np.arange(-np.ceil(r_min) + 1, np.ceil(r_min))
    dx, dy = np.meshgrid(range_, range_)
    window = np.maximum(0, r_min - np.sqrt(dx**2 + dy**2))
    weights = jsps.convolve(np.ones(domain_shape), window, mode="same")
    filtered_design = jsps.convolve(design, window, mode="same") / weights
    return np.flip(filtered_design, axis=0).ravel()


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
        loss = transform_design(args, y).mean() - target_vf  # .reshape(())
        return loss

    bisection = optx.Bisection(atol=1e-6, rtol=1e-6)

    b = optx.root_find(
        fn=volume_violation_fn,
        solver=bisection,
        y0=ub,
        args=design,
        options=dict(lower=lb, upper=ub),
        max_steps=256,
        throw=True,
    )
    # print("root = {b}", b=b.value)
    jax.debug.print("root = {b}", b=b.value)
    return transform_design(design, b.value)


def xu_projection(design: jax.Array, beta: float, eta: float):
    """Density projection used to obtain sharp black and white designs.
    Also Needed for volume preserving heavyside filter from Xu et al.

    Parameters
    ----------
    design : jax.Array
        Design array.
    beta : float
        Steepness of the heavy side function. Larger beta gives a sharper
        transition [more black and white designs]. Has to be greater than
        zero.
    eta : float
        Factor for preserving the volume fraction. Found using a bisection
        method. Should be between 0 and 1.

    Returns
    -------
    jax.Array
        Filtered design.

    """
    design = (jnp.tanh(beta * eta) + jnp.tanh(beta * (design - eta))) / (
        jnp.tanh(beta * eta) + jnp.tanh(beta * (1 - eta))
    )
    return design


def xu_volume_preserving_filter(
    design: jax.Array,
    beta: float,
    target_vf: float = None,
) -> jax.Array:
    """Volume preserving filter from Xu et al.

    See: https://doi.org/10.1007/s00158-009-0452-7

    The filter is applied to the design array in-place and projects the
    input design to a design that meets the target volume fraction.

    Parameters
    ----------
    design : jax.Array
        Input design.
    beta : float
        Steepness of the heavy side function. Larger beta gives a sharper
        transition [more black and white designs]. Has to be greater than
        zero.
    target_vf : float
        Target volume fraction to enforce on the design.

    Returns
    -------
    jax.Array
        Filtered design.
    """

    lb, ub = 0, 1

    # if target_vf is not provided, preserve the current volume fraction
    if target_vf is None:
        target_vf = design.mean()

    def transform_design(design, eta):
        # Sigmoidal transform
        transformed = xu_projection(design, beta, eta)
        return transformed

    def volume_violation_fn(y, args):
        loss = transform_design(args, y).mean() - target_vf
        return loss

    bisection = optx.Bisection(atol=1e-5, rtol=1e-5)

    sol = optx.root_find(
        fn=volume_violation_fn,
        solver=bisection,
        y0=0.5,
        args=design,
        options=dict(lower=lb, upper=ub),
        max_steps=64,
        throw=False,
    )

    return transform_design(design, sol.value)


def _threshold_design(rho: jax.Array, target_vf: float) -> jax.Array:
    k = jnp.floor(np.size(rho) * target_vf).astype(int)

    rho_f = rho.flatten()
    _, indices = jax.lax.top_k(rho_f, k)
    rho_t = jnp.zeros_like(rho_f)
    rho_t = rho_t.at[indices].set(1.0)
    rho_t = rho_t.reshape(rho.shape)
    return rho_t


def threshold_design(rho, problem):
    def _threshold_fn_host(rho, target_vf):
        rho = _threshold_design(rho, target_vf)

        return rho.astype(rho.dtype)

    result_shape_dtypes = jax.ShapeDtypeStruct(
        jnp.broadcast_shapes(rho.shape), rho.dtype
    )

    return jax.pure_callback(
        _threshold_fn_host,
        result_shape_dtypes,
        rho,
        problem["target_vf"],
        vmap_method="sequential",
    )
