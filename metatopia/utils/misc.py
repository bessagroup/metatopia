from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp


def get_grid_coords(shape: Tuple[int, int]) -> jax.Array:
    Ny, Nx = shape

    x = jnp.linspace(-1, 1, Nx)
    y = jnp.linspace(-1, 1, Ny)

    coords = jnp.meshgrid(x, y)
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    return coords


def serialise_tree(tree, name, output_dir):
    eqx.tree_serialise_leaves(f"{output_dir}/{name}.eqx", tree)


def serialise_array(array, array_name, output_dir):
    with open(f"{output_dir}/{array_name}.npy", "wb") as f:
        jnp.save(f, array)


def load_tree(tree, load_dir, name):
    model = eqx.tree_deserialise_leaves(f"{load_dir}/{name}.eqx", tree)
    return model
