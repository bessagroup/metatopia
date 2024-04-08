"""
Base class definitions.
"""
from typing import NamedTuple, Tuple, Callable
import equinox as eqx
import jax
import jax.random as jr

# There are three types of configs pertaining to topology optimisation, 
# dataset generation, and the meta-learning algorithm

class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    target_vf: float
    young: float
    poisson: float
    penalty: float
    young_min: float
    eta: float
    beta: float
    r_min: int

class LearnerConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    outer_steps: int


class DatasetConfig(NamedTuple):
    batch_size: int
    n_points: int
    generator_fn: Callable


class Domain(NamedTuple):
    """
    Problem domain specification. Later on, will include mask definitions.
    """
    shape: Tuple[int, int]


class Problem(eqx.Module):
    """
    Description of a topology optimization problem.
    """
    normals: jax.Array  # Shape (2, Nx+1, Ny+1)
    forces: jax.Array
    target_vf: float
    domain: Domain
    name: str | None = None


class TaskGenerator(eqx.Module):
    """
    Generates a batch of tasks for the meta-learner to train on.
    """
    batch_size: int
    n_points: int
    generator_fn: Callable

    def __call__(self, key: jr.PRNGKey):
        return self.generator_fn(self.batch_size, self.n_points, key=key)



