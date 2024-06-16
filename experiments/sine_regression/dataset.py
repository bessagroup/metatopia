"""
Dataset utilities
"""

# Modules
# =============================================================================
from functools import partial
from typing import Callable, Dict, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from equinox import AbstractVar


# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "WIP"

# =============================================================================


def generate_sinusoids(
    batch_size: int, num_points: int, key: jr.PRNGKey
) -> Tuple[jax.Array, jax.Array]:
    """
    Return data generated from sinusoids with a random amplitude and phase
    y = A * sin(x + phase)
    """
    k1, k2, k3 = jr.split(key, 3)

    amp = jr.uniform(key=k1, shape=(batch_size, 1, 1), minval=0.1, maxval=5.0)

    phase = jr.uniform(
        key=k2, shape=(batch_size, 1, 1), minval=0.0, maxval=jnp.pi
    )
    samples_x = jr.uniform(
        key=k3, shape=(batch_size, num_points, 1), minval=-5.0, maxval=5.0
    )

    samples_y = amp * jnp.sin(samples_x + phase)

    return samples_x, samples_y, amp, phase


@eqx.filter_jit
def generate_sin_tasks(
    batch_size: int,
    num_points: int,
    key: jax.random.PRNGKey,
    split_train_test: bool,
) -> Dict[str, Tuple[jax.Array, jax.Array]]:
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
    Dict[str, Tuple[jax.Array, jax.Array]]
        Dictionary with meta-training and meta-testing batches.
    """
    if split_train_test:
        x, y, amp, phase = generate_sinusoids(
            batch_size, num_points * 2, key=key
        )
        meta_train_x, meta_test_x = jnp.split(x, 2, axis=1)
        meta_train_y, meta_test_y = jnp.split(y, 2, axis=1)

    else:
        meta_train_x, meta_train_y, amp, phase = generate_sinusoids(
            batch_size, num_points, key=key
        )
        meta_test_x, meta_test_y = meta_train_x, meta_train_y

    return {
        "train": (meta_train_x, meta_train_y),
        "test": (meta_test_x, meta_test_y),
        "amp": amp,
        "phase": phase,
    }


class AbstractTaskIterator:
    generator_fn: AbstractVar[Callable]
    batch_size: AbstractVar[int]
    key: AbstractVar[jr.PRNGKey]

    def init_key(self, seed: int) -> None:
        return jr.PRNGKey(seed)

    def __iter__(self) -> "AbstractTaskIterator":
        return self

    def __next__(self):
        self.key, subkey = jr.split(self.key)
        return self.generator_fn(self.batch_size, key=subkey)


class SinTaskIterator(AbstractTaskIterator):
    batch_size: int
    key: jr.PRNGKey
    split_train_test: bool
    generator_fn: Callable

    def __init__(
        self,
        batch_size: int,
        num_points: int,
        seed: int,
        split_train_test: bool = True,
    ):
        self.batch_size = batch_size
        self.key = jr.PRNGKey(seed)
        self.generator_fn = partial(
            generate_sin_tasks,
            num_points=num_points,
            split_train_test=split_train_test,
        )


def sin_task_iterator(
    batch_size: int, num_points: int, split_train_test: bool = True, seed=int
) -> SinTaskIterator:
    return SinTaskIterator(
        batch_size=batch_size,
        num_points=num_points,
        seed=seed,
        split_train_test=split_train_test,
    )
