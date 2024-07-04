from typing import Tuple

import jax
import jax.numpy as jnp


def get_grid_coords(shape: Tuple[int, int]) -> jax.Array:
    Nx, Ny = shape
    coords = jnp.meshgrid(jnp.linspace(-1, 1, Nx), jnp.linspace(-1, 1, Ny))
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)
    return coords
