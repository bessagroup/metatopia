import jax
import jax.numpy as jnp
import jax.random as jr

N = 5
dummy_idx = N + 1

A = jnp.arange(N * N, dtype=jnp.float32).reshape((N, N))

# Generate coordinates within the domain
coords = jnp.meshgrid(jnp.arange(N), jnp.arange(N), indexing='xy')
coords = jnp.stack(coords, axis=-1)
coords = coords.reshape(-1, 2)

# Fill value to insert at random locations
fill_value = -1.0

n_max = 5


def replace_at_random_coords(A, *, key):
    # Preallocate with dummy_idx
    random_coords = jnp.full((n_max, 2), fill_value=dummy_idx)
    n_points = jnp.clip(jr.poisson(key, 3, shape=()), 1, 5)

    # jax.debug.print("Number of replaced points: {x}", x=n_points)
    # Choose n_points coordinates
    random_coords = jr.choice(key, coords, shape=(n_max, ), replace=False)

    A = A.at[tuple(random_coords.T)].set(fill_value)
    return A


# Randomly select how many coordinates to pick
key = jr.PRNGKey(3)
A = replace_at_random_coords(A, key=key)

print("Filled A:\n", A)
