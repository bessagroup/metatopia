"""
Base class definitions.
"""
from typing import NamedTuple, Tuple
import equinox as eqx
import jax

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

