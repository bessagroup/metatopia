import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import jax
import numpy as np
from typing import NamedTuple, Tuple
import equinox as eqx
from functools import partial
from metatopia import Problem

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

    return Problem(normals, forces, target_vf, name="MBB_beam")


###############################################################################
# Random boundary conditions
###############################################################################


def random_nodes(n_samples: int, domain_shape: Tuple, p_edge: float,
                 min_distance: int, *, key: jr.PRNGKey):

    Nx, Ny = domain_shape

    # Create a grid of node coordinates
    coords = jnp.meshgrid(jnp.arange(Nx), jnp.arange(Ny), indexing='xy')
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    def on_boundary(x):
        # Return true if the point is on the boundary
        on_x = jnp.isin(x[0], jnp.array([0, Nx]))
        on_y = jnp.isin(x[1], jnp.array([0, Ny]))
        return jnp.logical_or(on_x, on_y)

    def is_close(coords, points):
        diffs = coords[:, None, :] - points[None, :, :]
        close_mask = jnp.sum(diffs**2, axis=-1) < min_distance**2
        close_any = jnp.any(close_mask, axis=1)
        return close_any

    boundary_fn = jax.vmap(on_boundary)
    p = jnp.where(boundary_fn(coords), p_edge, 1.0)

    # Normalize the probabilities
    p = p / jnp.sum(p)

    def scan_fn(carry, xs):
        key, p = carry
        key, subkey = jr.split(key)

        new_point = jr.choice(key=key,
                              a=coords,
                              shape=(1, ),
                              p=p,
                              replace=False)

        mask = jnp.where(is_close(coords, new_point), 0.0, 1.0)
        p = p * mask
        p = p / jnp.sum(p)

        return (key, p), new_point

    _, sampled_nodes = jax.lax.scan(scan_fn,
                                    init=(key, p),
                                    xs=None,
                                    length=n_samples)

    return sampled_nodes


def generate_random_2D_problem(domain_shape: Tuple[int, int], p_edge: float,
                               min_distance: int, target_vf: float | None,
                               key: jr.PRNGKey):
    '''
    Generates a problem instance with random supports and random point loads.
    '''
    Ny, Nx = domain_shape

    normals = jnp.zeros((2, Nx + 1, Ny + 1))
    normals_x, normals_y = normals[0], normals[1]

    forces = jnp.zeros((2, Nx + 1, Ny + 1))
    forces_x, forces_y = forces[0], forces[1]

    # Sample all nodes in one go
    sampled_nodes = random_nodes(4,
                                 domain_shape,
                                 p_edge,
                                 min_distance,
                                 key=key)

    # One xy support, two x or y support, and one load
    xy_nodes = sampled_nodes[0, :]
    x_or_y_nodes = sampled_nodes[1:3, :]
    load_nodes = sampled_nodes[2, :]

    # Set the normals for the xy supports
    normals_x = normals_x.at[tuple(xy_nodes.T)].set(1.0)
    normals_y = normals_y.at[tuple(xy_nodes.T)].set(1.0)

    # Randomly choose to fix either x or y for the x_or_y supports
    fix_x = jr.bernoulli(key, p=0.5, shape=())
    fix_y = 1 - fix_x

    normals_x = normals_x.at[tuple(x_or_y_nodes.T)].set(fix_x)
    normals_y = normals_y.at[tuple(x_or_y_nodes.T)].set(fix_y)

    load_angles = jr.uniform(key, shape=(), minval=0.0, maxval=jnp.pi)
    forces_x = forces_x.at[tuple(load_nodes.T)].set(jnp.cos(load_angles))
    forces_y = forces_y.at[tuple(load_nodes.T)].set(jnp.sin(load_angles))

    normals = jnp.stack([normals_x, normals_y], axis=2)
    forces = jnp.stack([forces_x, forces_y], axis=2)

    vf_mean = 0.3
    vf_std = 0.2
    random_vf = vf_mean + jr.normal(key, shape=()) * vf_std
    random_vf = jnp.clip(random_vf, 0.1, 0.9)

    random_vf_fn = lambda: random_vf
    target_vf_fn = lambda: target_vf

    if target_vf is None:
        target_vf = -1.0

    target_vf = jax.lax.cond(target_vf < 0.0, random_vf_fn, target_vf_fn)

    return Problem(normals=normals,
                   forces=forces,
                   xy_nodes=xy_nodes,
                   x_or_y_nodes=x_or_y_nodes,
                   load_nodes=load_nodes,
                   load_angles=load_angles,
                   target_vf=target_vf,
                   sampled_nodes=sampled_nodes)


def generate_random_2D_problem_batch(
    batch_size: int,
    domain_shape: Tuple[int, int],
    p_edge: float,
    min_distance: int,
    key: jr.PRNGKey,
    target_vf: float | None = None,
):
    keys = jr.split(key, batch_size)
    return jax.vmap(
        partial(generate_random_2D_problem, domain_shape, p_edge, min_distance,
                target_vf))(keys)


def get_2D_mock_problem_generator_fn(domain_shape: Tuple[int, int],
                                     p_edge: float,
                                     min_distance: int,
                                     target_vf: float = -1.0,
                                     n_tasks: int = 1,
                                     fixed_key: jr.PRNGKey = jr.PRNGKey(0)):
    """
    This is quite similar to `get_2D_problem_generator_fn`, but it
    returns a generator that always the same n tasks. This is useful for
    evaluating whether the model can learn better initialisations on
    individual tasks.
    """
    single_generator = partial(generate_random_2D_problem_batch,
                               domain_shape=domain_shape,
                               p_edge=p_edge,
                               min_distance=min_distance,
                               target_vf=target_vf)

    # Split into n_tasks keys
    fixed_keys = jr.split(fixed_key, n_tasks)

    # We n_tasks sets of keys

    def generator_fn(batch_size: int, *, key: jr.PRNGKey):
        # Randomly draw one of the keys based on the input key
        random_int = jr.randint(key, (), 0, n_tasks)
        
        jax.debug.print("Fixed key: {x}", x=fixed_keys[random_int])

        # Make the whole batch the same task
        train_batch = single_generator(batch_size, key=fixed_keys[random_int])
        test_batch = single_generator(batch_size, key=fixed_keys[random_int])

        return train_batch, test_batch

    return generator_fn


def get_2D_problem_generator_fn(domain_shape: Tuple[int, int],
                                p_edge: float,
                                min_distance: int,
                                target_vf: float | None = None):

    single_generator = partial(generate_random_2D_problem_batch,
                               domain_shape=domain_shape,
                               p_edge=p_edge,
                               min_distance=min_distance,
                               target_vf=target_vf)

    def generator_fn(batch_size: int, *, key: jr.PRNGKey):
        k1, k2 = jr.split(key)
        train_batch = single_generator(batch_size, key=k1)

        # @partial(jax.vmap, in_axes=(0, None, None))
        # def perturb_load_angle(sample, eps, key):
        #     """
        #     By perturbing the load angles, we create tasks, which differ
        #     only slightly from the training tasks, thereby encouraging
        #     better generalisation/ adversarial robustness.

        #     """
        #     forces = sample.forces
        #     forces_x, forces_y = forces[:, :, 0], forces[:, :, 1]

        #     load_nodes = sample.load_nodes
        #     load_angles = sample.load_angles

        #     # Perturbed angles
        #     p_angles = load_angles + jr.normal(key=key,
        #                                        shape=load_angles.shape) * eps

        #     p_forces_x = forces_x.at[tuple(load_nodes.T)].set(
        #         jnp.cos(p_angles))
        #     p_forces_y = forces_y.at[tuple(load_nodes.T)].set(
        #         jnp.sin(p_angles))
        #     p_forces = jnp.stack([p_forces_x, p_forces_y], axis=2)

        #     return Problem(normals=sample.normals,
        #                    forces=p_forces,
        #                    xy_nodes=sample.xy_nodes,
        #                    load_nodes=sample.load_nodes,
        #                    load_angles=p_angles,
        #                    target_vf=sample.target_vf)

        # eps = 1e-2
        test_batch = train_batch
        return train_batch, test_batch

    return generator_fn


# [NOTE]: Add a mock, single task genereator, i.e. a generator which
# always generates the same task
