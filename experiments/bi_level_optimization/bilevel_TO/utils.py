"""Utilities for running bilevel TO experiments."""

import jax
import jax.numpy as jnp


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
