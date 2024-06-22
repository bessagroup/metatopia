"""
Base class definitions.
"""

from pathlib import Path
from typing import Callable, Dict, Literal, NamedTuple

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
    log_every_n: int


class ExperimentConfig(NamedTuple):
    mode: Literal["train", "load"]
    resume_checkpoint: Path
    base_learner: str
    context_learner: str
    model_seed: int
    train_seed: int
    validation_seed: int
    validation_steps: int
    validation_batch_size: int
    data_dir: Dict[str, Path] | None = None


class DatasetConfig(NamedTuple):
    batch_size: int


class Problem(eqx.Module):
    """
    Description of a topology optimization problem.
    """

    normals: jax.Array  # Shape (2, Nx+1, Ny+1)
    forces: jax.Array
    target_vf: float
    reference_compliance: float


class TaskGenerator(eqx.Module):
    """
    Generates a batch of tasks for the meta-learner to train on.
    """

    batch_size: int
    generator_fn: Callable

    # generator function must have a signature (batch_size, key) -> jax.Array

    def __call__(self, key: jr.PRNGKey):
        return self.generator_fn(self.batch_size, key=key)
