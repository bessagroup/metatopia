"""
Dataset utilities
"""

# Modules
# =============================================================================
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as onp
import matplotlib.pyplot as plt
from typing import Optional, Tuple

# Authorship and Credits
# =============================================================================
__author__ = 'Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)'
__credits__ = ['Igor Kuszczak']
__status__ = 'WIP'
# =============================================================================
#


def generate_sinusoids(
    batch_size: int,
    num_points: int,
    *,
    key: jax.random.PRNGKey,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Return data generated from sinusoids with a random amplitude and phase
    y = A * sin(x + phase)
    """
    k1, k2, k3 = jr.split(key, 3)
    dtype = jnp.float64

    amp = jr.uniform(key=k1,
                     shape=(batch_size, 1, 1),
                     dtype=dtype,
                     minval=0.1,
                     maxval=5.0)
    phase = jr.uniform(key=k2,
                       shape=(batch_size, 1, 1),
                       dtype=dtype,
                       minval=0.1,
                       maxval=jnp.pi)
    samples_x = jr.uniform(key=k3,
                           shape=(batch_size, num_points, 1),
                           dtype=dtype,
                           minval=-5.0,
                           maxval=5.0)

    samples_y = amp * jnp.sin(samples_x + phase)

    return samples_x, samples_y, amp, phase


def generate_sin_tasks(
    batch_size: int, num_points: int, *, key: jax.random.PRNGKey
) -> Tuple[Tuple[jax.Array, jax.Array], Tuple[jax.Array, jax.Array]]:
    """Generates random batches of sinusoidal tasks, dividing them into
    meta-train and meta-test sets of equal size

    Parameters
    ----------
    batch_size : int
        Batch size.
    num_points : int
        Number of points in each task.
    key : jax.random.PRNGKey
        Random key for reproducibility.

    Returns
    -------
    Tuple[Tuple[jax.Array, jax.Array], Tuple[jax.Array, jax.Array]]
        Two tuples, representing the meta-training and meta-testing 
        batches, respectively.
    """
    x, y, _, _ = generate_sinusoids(batch_size, num_points * 2, key=key)

    # Split half-half for meta-train and meta-val
    meta_train_x, meta_test_x = jnp.split(x, 2, axis=1)
    meta_train_y, meta_test_y = jnp.split(y, 2, axis=1)

    return (meta_train_x, meta_train_y), (meta_test_x, meta_test_y)
