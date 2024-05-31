"""
Base class definitions.
"""
from typing import NamedTuple, Tuple, Callable
import equinox as eqx
import jax
import jax.random as jr

# There are three types of configs pertaining to topology optimisation,
# dataset generation, and the meta-learning algorithm


class TopOptResult(eqx.Module):
    """
    A generic container for the results of a topology optimization problem.
    """
    compliance: float
    volume: float


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    young: float
    poisson: float
    penalty: float
    young_min: float
    r_min: int


class LearnerConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    outer_steps: int
    batch_size: int


class DatasetConfig(NamedTuple):
    batch_size: int


class Problem(eqx.Module):
    """
    Description of a topology optimization problem.
    """
    normals: jax.Array  # Shape (2, Nx+1, Ny+1)
    forces: jax.Array
    xy_nodes: jax.Array
    x_or_y_nodes: jax.Array
    load_nodes: jax.Array
    load_angles: jax.Array
    target_vf: float
    reference_compliance: float = None
    sampled_nodes: jax.Array = None
    name: str | None = None


class TaskGenerator(eqx.Module):
    """
    Generates a batch of tasks for the meta-learner to train on.
    """
    batch_size: int
    generator_fn: Callable

    # generator function must have a signature (batch_size, key) -> jax.Array

    def __call__(self, key: jr.PRNGKey):
        return self.generator_fn(self.batch_size, key=key)
