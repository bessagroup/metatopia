import jax.numpy as jnp
import jax.random as jr
import jax
import numpy as np
from typing import NamedTuple, Tuple
import equinox as eqx
from functools import partial
from metatopia import Domain, Problem

###############################################################################
# Example problem factory
###############################################################################


def mbb_beam(Nx=64, Ny=64, target_vf=0.5):
    """Textbook beam example."""
    X, Y = 0, 1

    normals = jnp.zeros((Nx + 1, Ny + 1, 2))
    normals = normals.at[-1, -1, Y].set(1.0)
    normals = normals.at[0, :, X].set(1.0)

    forces = jnp.zeros((Nx + 1, Ny + 1, 2))
    forces = forces.at[0, 0, Y].set(-1.0)

    domain = Domain(shape=(Nx, Ny))

    return Problem(normals, forces, target_vf, domain, name="MBB_beam")


###############################################################################
# Random boundary conditions
###############################################################################


def random_nodes(n_samples: int, domain: Domain, p_edge: float,
                 key: jr.PRNGKey):
    """
    Randomly sample n_nodes 
    """
    Nx, Ny = domain.shape

    # Create a grid of node coordinates
    coords = jnp.meshgrid(jnp.arange(Nx + 1),
                          jnp.arange(Ny + 1),
                          indexing='xy')
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    def on_boundary(x):
        # Return true if the point is on the boundary
        on_x = jnp.isin(x[0], jnp.array([0, Nx]))
        on_y = jnp.isin(x[1], jnp.array([0, Ny]))
        return jnp.logical_or(on_x, on_y)

    boundary_fn = jax.vmap(on_boundary)

    # Set up a probablity distribution for the nodes
    p = jnp.where(boundary_fn(coords), p_edge, 1.0)

    # Normalize the probabilities
    p = p / jnp.sum(p)

    random_coords = jr.choice(key=key,
                              a=coords,
                              shape=(n_samples, ),
                              p=p,
                              replace=False)
    # Random coords has shape (n_samples, 2)

    return random_coords


def generate_random_2D_problem(domain: Domain, target_vf: float, p_edge: float,
                               key: jr.PRNGKey):
    '''
    Generates a random problem with random supports and random point loads.
    '''
    Nx, Ny = domain.shape

    normals = jnp.zeros((2, Nx + 1, Ny + 1))
    normals_x, normals_y = normals[0], normals[1]

    forces = jnp.zeros((2, Nx + 1, Ny + 1))
    forces_x, forces_y = forces[0], forces[1]

    # Sample 3 nodes randomly - one for xy support, one for x or y support,
    # and one for the load
    sampled_nodes = random_nodes(3, domain, p_edge, key=key)

    # Split the nodes
    xy_nodes = sampled_nodes[0]
    x_or_y_nodes = sampled_nodes[1]
    load_nodes = sampled_nodes[2]

    # Set the normals for the xy supports
    normals_x = normals_x.at[tuple(xy_nodes.T)].set(1.0)
    normals_y = normals_y.at[tuple(xy_nodes.T)].set(1.0)

    # Randomly choose to fix either x or y for the x_or_y supports
    fix_x = jr.bernoulli(key, p=0.5, shape=())
    fix_y = 1 - fix_x

    normals_x = normals_x.at[tuple(x_or_y_nodes.T)].set(fix_x)
    normals_y = normals_y.at[tuple(x_or_y_nodes.T)].set(fix_y)

    angles = jnp.array([0, jnp.pi * 0.5, jnp.pi, 1.5 * jnp.pi])
    load_angles = jr.choice(key, angles, (), replace=False)

    forces_x = forces_x.at[tuple(load_nodes.T)].set(jnp.cos(load_angles))
    forces_y = forces_y.at[tuple(load_nodes.T)].set(jnp.sin(load_angles))

    normals = jnp.stack([normals_x, normals_y], axis=2)
    forces = jnp.stack([forces_x, forces_y], axis=2)

    return Problem(normals, forces, target_vf, domain)


def generate_random_2D_problem_batch(batch_size: int, domain: Domain,
                                     target_vf: float, p_edge: float, *,
                                     key: jr.PRNGKey):
    keys = jr.split(key, batch_size)
    return jax.vmap(
        partial(generate_random_2D_problem, domain, target_vf, p_edge))(keys)


def get_2D_problem_generator_fn(domain: Domain, target_vf: float,
                                p_edge: float):

    single_generator = partial(generate_random_2D_problem_batch,
                               domain=domain,
                               target_vf=target_vf,
                               p_edge=p_edge)

    # Here, we need to generate train and test tasks
    # We can use the same generator for both but we need to split the key

    def generator_fn(batch_size: int, key: jr.PRNGKey):
        # Split half-half for meta-train and meta-test
        train_key, test_key = jr.split(key, 2)
        meta_train = single_generator(batch_size, key=train_key)
        meta_test = single_generator(batch_size, key=test_key)

        return meta_train, meta_test

    return generator_fn


if __name__ == "__main__":
    Nx, Ny = 3, 3
    domain = Domain(shape=(Nx, Ny))
    key = jr.PRNGKey(0)
    p_edge = 10.0
    n_nodes = 1
    batch_size = 10
    keys = jr.split(key, batch_size)

    normals, forces = jax.vmap(generate_random_2D_problem,
                               in_axes=(None, None, 0))(domain, p_edge, keys)

    # # From first batch
    # print("Normals:\n", normals[0])
    # print("Forces:\n", forces[0])

    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(2, 2, figsize=(10, 5))

    # ax[0, 0].imshow(normals[0, 0])
    # ax[0, 0].set_title("Normals x")

    # ax[0, 1].imshow(normals[0, 1])
    # ax[0, 1].set_title("Normals y")

    # ax[1, 0].imshow(forces[0, 0])
    # ax[1, 0].set_title("Forces x")

    # ax[1, 1].imshow(forces[0, 1])
    # ax[1, 1].set_title("Forces y")

    # plt.tight_layout()
    # plt.show()
