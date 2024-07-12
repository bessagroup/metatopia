import os
import time
from typing import NamedTuple

# from metatopia import Problem
import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpy.random as npr

import metatopia as mtp


jax.config.update("jax_enable_x64", True)


def random_nodes(n, Ny, Nx, p_edge=10.0, p_matrix=None, r_scale=0.5):
    shape = (Nx + 1, Ny + 1)
    n_max = shape[0] * shape[1]
    node_args = np.arange(n_max)

    if p_matrix is None:
        p_matrix = np.full(shape=shape, fill_value=p_edge)
        p_matrix[1:-1, 1:-1] = 1.0

    coords = np.indices(np.array(shape))  # .T
    coords = coords.reshape(2, -1) / np.array([Nx, Ny]).reshape(2, 1) - 0.5

    coords = coords.T
    nodes = []

    for _ in range(n):
        p_matrix /= p_matrix.sum()
        probs = p_matrix.ravel()
        node_i = np.random.choice(node_args, size=1, replace=False, p=probs)
        nodes.append(node_i)
        R = 0.5 / np.sqrt(n)
        rbf = np.exp(
            -np.sum((coords - coords[node_i]) ** 2, axis=1)
            / (r_scale * R) ** 2
        )
        rbf = rbf.reshape(shape)
        p_matrix = p_matrix * (1 - rbf)

    nodes = np.array(nodes)

    return nodes, p_matrix


def random_problem(
    Nx=64,
    Ny=64,
    target_vf=0.5,
    mask_prob=0.0,
    debug_plot=False,
    r_scale=0.5,
    p_edge=100.0,
):
    """
    Generates a random problem with a random mask, random supports and random point loads

    Parameters
    ----------
    Nx : int, optional
        Nx of the domain. The default is 60.
    Ny : int, optional
        Ny of the domain. The default is 60.
    target_vf : float, optional
        Prescribed volume fraction
    mask_prob : float, optional
        Probability of adding a mask. The default is 0.25.
        The mask is generated with a random aspect ratio,
        and is either aligned with a corner of the domain, or
        at the edge, centered

    r_scale: float, optional
        scale of the radial basis function, that controls how
        close the forces/supports can be to each other
    """

    normals = np.zeros((Nx + 1, Ny + 1, 2))
    normals = normals.reshape(-1, 2)

    forces = np.zeros((Nx + 1, Ny + 1, 2))
    forces = forces.reshape(-1, 2)

    # choices:
    if np.random.rand(1) < 0.5:
        # at least 1 support x, y, + at least 1 support x or y
        n_xy_nodes = max(1, np.random.poisson(1))
        n_x_or_y_nodes = max(1, np.random.poisson(1))

        xy_node, p_matrix = random_nodes(
            n_xy_nodes,
            Ny,
            Nx,
            p_edge=p_edge,
            r_scale=r_scale,
        )
        normals[:, 0][xy_node] = 1.0
        normals[:, 1][xy_node] = 1.0

        x_or_y_node, p_matrix = random_nodes(
            n_x_or_y_nodes,
            Ny,
            Nx,
            p_matrix=p_matrix,
            p_edge=p_edge,
            r_scale=r_scale,
        )

        for node in x_or_y_node:
            if np.random.rand(1) > 0.5:
                normals[:, 0][node] = 1.0
            else:
                normals[:, 1][node] = 1.0
    else:
        # at least 2 ux + uy or 2uy + ux
        dir1 = np.random.choice([0, 1])
        nodes_dir1 = max(2, np.random.poisson(1))
        nodes_dir2 = max(1, np.random.poisson(1))

        node_dir1, p_matrix = random_nodes(
            nodes_dir1,
            Ny,
            Nx,
            p_edge=p_edge,
            r_scale=r_scale,
        )
        node_dir2, p_matrix = random_nodes(
            nodes_dir2,
            Ny,
            Nx,
            p_matrix=p_matrix,
            p_edge=p_edge,
            r_scale=r_scale,
        )

        normals[:, dir1][node_dir1] = 1.0
        normals[:, 1 - dir1][node_dir2] = 1.0

    normals = normals.reshape(Nx + 1, Ny + 1, 2)

    n_load = max(1, np.random.poisson(2))
    random_angle = np.random.choice([0, np.pi * 0.5, np.pi, 1.5 * np.pi])

    load_nodes, p_matrix = random_nodes(
        n_load,
        Ny,
        Nx,
        p_matrix=p_matrix,
        p_edge=p_edge,
        r_scale=r_scale,
    )

    forces[:, 0][load_nodes] = np.cos(random_angle)
    forces[:, 1][load_nodes] = np.sin(random_angle)
    forces = forces.reshape(Nx + 1, Ny + 1, 2)

    # # create 5 subplots to visualize mask, forces and supports
    # if debug_plot:
    #     fig, axs = plt.subplots(1, 6, figsize=(20, 4))
    #     axs[0].imshow(mask)
    #     axs[0].set_title("mask")

    #     axs[1].imshow(forces[:, :, 0].T)
    #     axs[1].set_title("forces X")

    #     axs[2].imshow(forces[:, :, 1].T)
    #     axs[2].set_title("forces Y")

    #     axs[3].imshow(normals[:, :, 0].T)
    #     axs[3].set_title("supports X")

    #     axs[4].imshow(normals[:, :, 1].T)
    #     axs[4].set_title("supports Y")

    #     axs[5].imshow(p_matrix.T)
    #     axs[5].set_title("p_matrix")
    #     plt.show()
    strain_energy = None

    return {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "strain_energy": strain_energy,
    }


# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------
np.random.seed(0)
Nx, Ny = 64, 64
data_path = "dataset_10"
os.makedirs(data_path, exist_ok=True)


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    young: float
    poisson: float
    young_min: float
    penalty: float
    r_min: float


to_cfg = TopOptConfig(
    Nx=Nx,
    Ny=Ny,
    young=1.0,
    poisson=0.3,
    young_min=1e-9,
    penalty=3.0,
    r_min=2.0,
)

vf_min = 0.1
vf_max = 0.5
n_problems = 3  # for the for loop
debug_plot = False  # set to True to visualize the problem
p_edge = 100.0  # probability ratio of drawing nodes at the edges/middle of the domain

solver = mtp.solver.setup_solver_cvxopt(to_cfg)
domain_shape = (Nx, Ny)
key = jax.random.PRNGKey(0)
k1, k2 = jax.random.split(key)

# for i in range(n_problems):
j = 0
while j < n_problems:
    random_vf = npr.uniform(low=vf_min, high=vf_max)

    problem = random_problem(
        Nx=Nx,
        Ny=Ny,
        target_vf=random_vf,
        debug_plot=debug_plot,
        p_edge=p_edge,
    )
    ref_design = jnp.ones(domain_shape) * problem["target_vf"]
    init_compliance, init_ce = solver(ref_design, problem)

    # Postprocessing for the initial strain energy field for better
    # distribution of values
    init_ce = np.log1p(init_ce)

    def normalize(x):
        return (x - np.min(x)) / (np.max(x) - np.min(x))

    init_ce = 2.0 * (normalize(init_ce)) - 1.0

    problem["reference_compliance"] = init_compliance
    problem["strain_energy"] = init_ce

    if problem["reference_compliance"] < 1e6:
        print(f"Problem {j}")
        print(f"Target volume fraction: {problem['target_vf']:.4f}")
        print(f"Reference compliance: {problem['reference_compliance']:.4f}")
        print(f"Strain energy sum: {jnp.mean(init_ce):.4f}")
        data = problem

        np.savez(f"{data_path}/problem_{j:06d}.npz", **data)
        j += 1
    else:
        print("Skipping problem with compliance > 1e6")

    import matplotlib.pyplot as plt
