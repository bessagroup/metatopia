import jax.numpy as jnp
from typing import Callable, Tuple
import metatopia as mtp
import jax.lax as lax
import jax
from functools import wraps
from jax.experimental import io_callback


def get_grid_coords(shape: Tuple[int, int]) -> jax.Array:
    Nx, Ny = shape
    coords = jnp.meshgrid(jnp.linspace(-1, 1, Nx), jnp.linspace(-1, 1, Ny))
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)
    return coords


def _verbose_print(n_steps: int, meta_loss: float, total_steps: int,
                   print_rate: int) -> None:
    if (n_steps % print_rate == 0) or (n_steps == total_steps - 1):
        mtp.logger.info(f"Step: {int(n_steps)}, Loss: {meta_loss:.4f}")


def verbose_print(n_steps, meta_loss, total_steps, print_rate):
    return io_callback(_verbose_print, None, n_steps, meta_loss, total_steps,
                       print_rate)
