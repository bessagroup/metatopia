import os
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.random as npr
from functools import partial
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


def find_closest_grid_coord(point, grid_coords):
    distances = np.linalg.norm(grid_coords - point, axis=1)
    closest_index = np.argmin(distances)
    return grid_coords[closest_index]


def rbff(coords, point, r_scale):
    R = 0.5 / np.sqrt(2)
    rbf = np.exp(
        -np.sum((coords[None, :, :] - point[:, None, :]) ** 2, axis=-1)
        / (r_scale * R) ** 2
    )
    return rbf


def random_line(n, Ny, Nx, p_edge=10.0, p_matrix=None, r_scale=0.5, 
                distributed_bcs_angles = [0, np.pi/2, np.pi]):
    shape = (Nx + 1, Ny + 1)
    n_max = shape[0] * shape[1]
    node_args = np.arange(n_max)

    Nn = np.max(shape)

    if p_matrix is None:
        p_matrix = np.full(shape=shape, fill_value=p_edge)
        p_matrix[1:-1, 1:-1] = 1.0

    coords = np.indices(np.array(shape))  # .T
    coords = coords.reshape(2, -1) / np.array([Nx, Ny]).reshape(2, 1) - 0.5
    coords = coords.T
    nodes = []

    def angle_filter(node_coords):
        pmat = np.zeros_like(p_matrix)
        if distributed_bcs_angles is not None:
            for angle in distributed_bcs_angles:
                node_idx = (node_coords[0] +0.5) * np.array([Nx, Ny])
                if angle < np.pi/4:
                    dx = 1
                    dy = np.tan(angle)
                
                else:
                    dx = 1/np.tan(angle)
                    dy = 1
                for j in np.arange(-Nn, Nn):
                    carry_prob = 1.0
                    xi = np.round(j * dx) + node_idx[0] 
                    yi = np.round(j * dy) + node_idx[1]
                    if xi>=0 and xi<=Nx and yi>=0 and yi<=Ny:
                        # added to avoid intersections
                        carry_prob = np.minimum(carry_prob, p_matrix[int(xi), int(yi)])
                        pmat[int(xi), int(yi)] = np.minimum(1, carry_prob)
        else:
            pmat = np.ones_like(p_matrix)

        return pmat

    p_line = p_matrix.copy()
    for _ in range(2):
        p_line /= p_line.sum()
        probs = p_line.ravel()
        node_i = np.random.choice(node_args, size=1, replace=False, p=probs)
        nodes.append(node_i)
        R = 0.5 / np.sqrt(2)
        rbf = np.exp(
            -np.sum((coords - coords[node_i]) ** 2, axis=1)
            / (r_scale * R) ** 2
        )
        rbf = rbf.reshape(shape)
        p_matrix = p_matrix * (1 - rbf)
        p_line = p_line * (1 - rbf)
        pang = angle_filter(coords[node_i])
        p_line = p_line * pang*100

    c1, c2 = coords[nodes]
    a = np.linspace(0, 1, 2 * Nx)
    interpolated = c1 * a[:, None] + (1.0 - a)[:, None] * c2
    interp_coords = np.zeros_like(interpolated)
    for i, p in enumerate(interpolated):
        closest = find_closest_grid_coord(p, coords)
        interp_coords[i] = closest

    interp_coords = np.unique(interp_coords, axis=0)

    for c in interp_coords:
        nodes.append(
            np.array([np.argwhere(np.all(coords == c, axis=1))[0][0]])
        )

    nodes = np.unique(np.array(nodes), axis=0)
    node_coords = coords[nodes]

    rbfs = rbff(coords, node_coords, r_scale)[:, 0, :]
    rbfs = np.max(rbfs, axis=0)

    p_matrix = p_matrix * (1 - rbfs).reshape(shape)
    return nodes, p_matrix


def random_problem(
    Nx=64,
    Ny=64,
    target_vf=0.5,
    r_scale=0.5,
    p_edge=100.0,
    n_distributed_poisson = 2,
    min_n_distributed = 1, 
    distributed_bcs_angles = [0, np.pi/2, np.pi/4], 
):
    """
    Generates a random problem with a random mask, random supports and
    random point loads

    Parameters
    ----------
    Nx : int, optional
        Nx of the domain. The default is 60.
    Ny : int, optional
        Ny of the domain. The default is 60.
    target_vf : float, optional
        Prescribed volume fraction

    r_scale: float, optional
        scale of the radial basis function, that controls how
        close the forces/supports can be to each other

    min_n_distributed: int, optional
        minimum number of distributed boundary conditions
    n_distributed_poisson: int, optional
        Poisson distribution parameter, tha is used to determine the number of 
        distributed boundary conditions
    
    """

    # iniitalize arrays for Normals(supports) and Forces
    # non-zero value means that there is a support or force

    normals = np.zeros((Nx + 1, Ny + 1, 2))
    normals = normals.reshape(-1, 2)
    forces = np.zeros((Nx + 1, Ny + 1, 2))
    forces = forces.reshape(-1, 2)

    sopt = np.random.rand(1) < 0.5

    if sopt:
        n_xy_nodes = max(1, np.random.poisson(1))
        n_x_or_y_nodes = max(1, np.random.poisson(1))
        n_supports  = n_xy_nodes + n_x_or_y_nodes
    else:
        nodes_dir1 = max(2, np.random.poisson(1))
        nodes_dir2 = max(1, np.random.poisson(1))
        n_supports = nodes_dir1 + nodes_dir2

    n_load = max(1, np.random.poisson(2))
    n_bcs = n_supports + n_load
    n_line_bcs = min(max(min_n_distributed, np.random.poisson(n_distributed_poisson)), n_bcs)
    is_distributed = np.random.choice(np.arange(n_bcs), n_line_bcs, replace=False)

    #prob_distributed_supports = max_n_distributed/n_bcs 
    #prob_distributed_loads = max_n_distributed/n_bcs
    p_matrix = np.ones((Nx + 1, Ny + 1)) * p_edge
    p_matrix[1:-1, 1:-1] = 1.0

    dist_p_counter = 0
    # choices:
    if sopt:
        # at least 1 support x, y, + at least 1 support x or y
        # n_xy_nodes = max(1, np.random.poisson(1))
        # n_x_or_y_nodes = max(1, np.random.poisson(1))

        for nik in range(n_xy_nodes):

            if dist_p_counter in is_distributed:
                nodes_fn = partial(random_line, distributed_bcs_angles=distributed_bcs_angles)
            else:
                nodes_fn = random_nodes

            dist_p_counter += 1
            xy_node, p_matrix = nodes_fn(
                1,
                Ny,
                Nx,
                p_matrix=p_matrix,
                p_edge=p_edge,
                r_scale=r_scale,
            )
            normals[:, 0][xy_node] = 1.0
            normals[:, 1][xy_node] = 1.0

        for nikk in range(n_x_or_y_nodes):

            if dist_p_counter in is_distributed:
                nodes_fn = partial(random_line, distributed_bcs_angles=distributed_bcs_angles)
            else:
                nodes_fn = random_nodes
            
            dist_p_counter += 1
            x_or_y_node, p_matrix = nodes_fn(
                1,
                Ny,
                Nx,
                p_matrix=p_matrix,
                p_edge=p_edge,
                r_scale=r_scale,
            )

            if np.random.rand(1) > 0.5:
                normals[:, 0][x_or_y_node] = 1.0
            else:
                normals[:, 1][x_or_y_node] = 1.0
    else:
        # at least 2 ux + uy or 2uy + ux
        dir1 = np.random.choice([0, 1])


        for nik in range(nodes_dir1):
            if dist_p_counter in is_distributed:
                nodes_fn = partial(random_line, distributed_bcs_angles=distributed_bcs_angles)
            else:
                nodes_fn = random_nodes
            
            dist_p_counter += 1
            node_dir1, p_matrix = nodes_fn(
                1,
                Ny,
                Nx,
                p_matrix=p_matrix,
                p_edge=p_edge,
                r_scale=r_scale,
            )

            normals[:, dir1][node_dir1] = 1.0

        for nik in range(nodes_dir2):

            if dist_p_counter in is_distributed:
                nodes_fn = partial(random_line, distributed_bcs_angles=distributed_bcs_angles)
            else:
                nodes_fn = random_nodes
            dist_p_counter += 1

            node_dir2, p_matrix = nodes_fn(
                1,
                Ny,
                Nx,
                p_matrix=p_matrix,
                p_edge=p_edge,
                r_scale=r_scale,
            )

            normals[:, 1 - dir1][node_dir2] = 1.0

    # Random loads:


    for i in range(n_load):
        random_angle = npr.uniform(0, 2 * np.pi)

        if dist_p_counter in is_distributed:
            nodes_fn = partial(random_line, distributed_bcs_angles=distributed_bcs_angles)
        else:
            nodes_fn = random_nodes
    
        dist_p_counter += 1
        load_nodes, p_matrix = nodes_fn(
            1,
            Ny,
            Nx,
            p_matrix=p_matrix,
            p_edge=p_edge,
            r_scale=r_scale,
        )

        forces[:, 0][load_nodes] = np.cos(random_angle)
        forces[:, 1][load_nodes] = np.sin(random_angle)

    normals = normals.reshape(Nx + 1, Ny + 1, 2)
    forces = forces.reshape(Nx + 1, Ny + 1, 2)

    # # create 5 subplots to visualize mask, forces and supports
    strain_energy = None

    nb = np.any(normals>0, axis = 2)
    fb = np.any(forces>0, axis = 2)
    overlaps = np.logical_and(fb, nb).any()

    if overlaps:
        return random_problem(Nx, Ny, 
                              target_vf, r_scale, p_edge, 
                              n_distributed_poisson,
                              min_n_distributed, distributed_bcs_angles)
    else:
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
Nx, Ny = 128, 128
Lx, Ly = 64, 64


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    young: float
    poisson: float
    young_min: float
    penalty: float
    r_min: float


to_cfg = TopOptConfig(
    Nx=Nx,
    Ny=Ny,
    Lx=Lx,
    Ly=Ly,
    young=1.0,
    poisson=0.3,
    young_min=1e-9,
    penalty=3.0,
    r_min=2.0,
)


# directory = "experiments/topology_optimisation/data/default/ood"


def process_strain_energy(ce):
    ce = np.log(ce)
    ce = 2.0 * (ce - np.min(ce)) / (np.max(ce) - np.min(ce)) - 1.0
    return ce


# from metatopia.dataset import get_iterator_fn

# iterator_fn = get_iterator_fn(directory, seed=0)

# iterator = iterator_fn(batch_size=1)
# negative_counter = 0

# for i, problem in enumerate(iterator):
#     domain_shape = (Ny, Nx)
#     ref_design = jnp.ones(domain_shape) * problem["target_vf"]

#     solver = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)
#     init_compliance, ce = solver(ref_design, problem)
#     is_negative = ce.min() < 0.0 and abs(ce.min()) > 1e-6
#     if is_negative:
#         print(f"Negative compliance: {ce.min()} in sample {i}")
#         print(f"Volume fraction: {problem['target_vf']}")
#         negative_counter += 1


# print(f"Negative values in compliance: {negative_counter}")

# import matplotlib.pyplot as plt


# fig, axs = plt.subplots(1, 2, figsize=(10, 5))
# axs[0].imshow(ce.reshape(Ny, Nx))
# axs[0].set_title("Strain energy upscaled")
# axs[0].scatter(np.where(ce < 0)[1], np.where(ce < 0)[0], c="r", s=10)
# axs[1].imshow(problem["strain_energy"].reshape(Ny, Nx))
# axs[1].set_title("Strain energy original")
# # Show where the negative values are

# plt.show()

# print("Initial compliance:", init_compliance)


# Load a sample from the test set, calculate the compliance and strain energy and compare with the reference values

# Load the sample
# data = np.load("experiments/topology_optimisation/data/new/test/problem_000000.npz")


def generate_dataset():
    data_path = "dataset_ood"
    vf_min = 0.1
    vf_max = 0.5
    n_problems = 1_000  # for the for loop
    p_edge = 100.0  # probability ratio of drawing nodes at the edges/middle of the domain

    solver = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)
    domain_shape = (Nx, Ny)

    j = 0
    skipped_problems = 0

    t0 = time.time()

    while j < n_problems:
        random_vf = npr.uniform(low=vf_min, high=vf_max)

        problem = random_problem(
            Nx=Nx,
            Ny=Ny,
            target_vf=random_vf,
            p_edge=p_edge,
            prob_distributed_loads=0.1,
            prob_distributed_supports=0.1,
        )

        ref_design = jnp.ones(domain_shape) * problem["target_vf"]
        init_compliance, init_ce = solver(ref_design, problem)

        if init_compliance > 0.0 and not np.isnan(init_compliance).any():
            problem["reference_compliance"] = init_compliance
            problem["strain_energy"] = process_strain_energy(init_ce)
            data = problem

            np.savez(f"{data_path}/problem_{j:06d}.npz", **data)
            j += 1

            if j % 100 == 0:
                print(f"Generated {j} problems.")
        else:
            print("Skipping problem.")
            skipped_problems += 1

    print("Dataset generation completed.")

    t1 = time.time()

    print(f"Time per problem: {(t1 - t0)/n_problems:.2f} s")
    print(f"Skipped {skipped_problems} problems.")


if __name__ == "__main__":
    generate_dataset()
