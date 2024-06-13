import jax
import time
import numpy as np
import matplotlib.pyplot as plt
import metatopia as mtp
#from metatopia import Problem
import equinox as eqx
import jax.numpy as jnp
import os

jax.config.update("jax_enable_x64", True)

class Problem(eqx.Module):
    """
    Description of a topology optimization problem.
    """
    normals: jax.Array  # Shape (2, Nx+1, Ny+1)
    forces: jax.Array
    #xy_nodes: jax.Array
    #load_nodes: jax.Array
    #load_angles: jax.Array
    target_vf: float
    reference_compliance: float = None
    #name: str | None = None


def random_nodes(n, height, width, mask, prob_factor=10., p_matrix=None,
                 r_scale=0.5):
    shape = (width+1, height+1)
    n_max = shape[0] * shape[1]
    node_args = np.arange(n_max)

    mask_n = np.zeros(shape)
    mask_n[1:, 1:] = mask_n[1:, 1:] + 1 - mask.T
    mask_n[:-1, :-1] = mask_n[:-1, :-1] + 1 - mask.T
    mask_n[1:, :-1] = mask_n[1:, :-1] + 1 - mask.T
    mask_n[:-1, 1:] = mask_n[:-1, 1:] + 1 - mask.T
    mask_n[mask_n > 0] = 1

    if p_matrix is None:
        p_matrix = np.full(shape=shape, fill_value=prob_factor)
        p_matrix[1:-1, 1:-1] = 1.0
        p_matrix = p_matrix * (1 - mask_n)

    coords = np.indices(np.array(shape))  # .T
    coords = coords.reshape(
        2, -1) / np.array([width, height]).reshape(2, 1) - 0.5

    coords = coords.T
    nodes = []
    for i in range(n):
        p_matrix /= p_matrix.sum()
        probs = p_matrix.ravel()
        node_i = np.random.choice(node_args, size=1,
                                  replace=False, p=probs)
        nodes.append(node_i)
        R = 0.5 / np.sqrt(n)
        rbf = np.exp(-np.sum((coords -
                              coords[node_i])**2, axis=1) / (r_scale*R)**2)
        rbf = rbf.reshape(shape)
        p_matrix = p_matrix * (1-rbf)

    nodes = np.array(nodes)

    return nodes, p_matrix

def random_mask(height, width, aspect_ratio):
    '''generate a rectangular mask, 
    of a height and width, = height * aspect ratio and width * aspect ratio
    '''

    mask = np.ones((height, width))

    if np.random.rand(1) > 0.5:
        # starting at the corner of the image
        mask[0:int(aspect_ratio * height), 0:int(aspect_ratio * width)] = 0
    else:
        # centered at the edge
        mw = int(aspect_ratio * width)
        mask[0: int(aspect_ratio * height), (width - mw) //
             2: - (width - mw)//2] = 0
    return mask


def random_problem(width=64, height=64, target_vf=0.5,
                   mask_prob=0.,
                   debug_plot=False,
                   r_scale=0.5,
                   prob_factor=100.,):
    '''
    Generates a random problem with a random mask, random supports and random point loads

    Parameters
    ----------
    width : int, optional
        width of the domain. The default is 60.
    height : int, optional
        height of the domain. The default is 60.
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
    '''

    if np.random.rand(1) < mask_prob:
        mask = random_mask(height, width, np.random.uniform(0.2, 0.5))
    else:
        mask = np.ones((height, width))

    normals = np.zeros((width + 1, height + 1, 2))
    normals = normals.reshape(-1, 2)

    forces = np.zeros((width + 1, height + 1, 2))
    forces = forces.reshape(-1, 2)

    # choices:
    if np.random.rand(1) < 0.5:
        # at least 1 support x, y, + at least 1 support x or y
        n_xy_nodes = max(1, np.random.poisson(1))
        n_x_or_y_nodes = max(1, np.random.poisson(1))

        xy_node, p_matrix = random_nodes(n_xy_nodes, height, width, mask,
                                         prob_factor=prob_factor,
                                         r_scale=r_scale)
        normals[:, 0][xy_node] = 1.0
        normals[:, 1][xy_node] = 1.0

        x_or_y_node, p_matrix = random_nodes(n_x_or_y_nodes, height,
                                             width, mask, p_matrix=p_matrix,
                                             prob_factor=prob_factor,
                                             r_scale=r_scale)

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

        node_dir1, p_matrix = random_nodes(nodes_dir1, height, width, mask,
                                           prob_factor=prob_factor,
                                           r_scale=r_scale)
        node_dir2, p_matrix = random_nodes(nodes_dir2, height, width, mask,
                                           p_matrix=p_matrix,
                                           prob_factor=prob_factor,
                                           r_scale=r_scale)

        normals[:, dir1][node_dir1] = 1.0
        normals[:, 1 - dir1][node_dir2] = 1.0

    normals = normals.reshape(width + 1, height + 1, 2)

    n_load = max(1, np.random.poisson(2))
    random_angle = np.random.choice([0, np.pi * 0.5, np.pi, 1.5*np.pi])

    load_nodes, p_matrix = random_nodes(
        n_load, height, width, mask, p_matrix=p_matrix,
        prob_factor=prob_factor,
        r_scale=r_scale)

    forces[:, 0][load_nodes] = np.cos(random_angle)
    forces[:, 1][load_nodes] = np.sin(random_angle)
    forces = forces.reshape(width + 1, height + 1, 2)

    # create 5 subplots to visualize mask, forces and supports
    if debug_plot:
        fig, axs = plt.subplots(1, 6, figsize=(20, 4))
        axs[0].imshow(mask)
        axs[0].set_title('mask')

        axs[1].imshow(forces[:, :, 0].T)
        axs[1].set_title('forces X')

        axs[2].imshow(forces[:, :, 1].T)
        axs[2].set_title('forces Y')

        axs[3].imshow(normals[:, :, 0].T)
        axs[3].set_title('supports X')

        axs[4].imshow(normals[:, :, 1].T)
        axs[4].set_title('supports Y')

        axs[5].imshow(p_matrix.T)
        axs[5].set_title('p_matrix')
        plt.show()

    return Problem(normals, forces, target_vf)


# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------
np.random.seed(0)
Nx, Ny = 64, 64
data_path = "dataset_10"
os.makedirs(data_path, exist_ok=True)

topopt_cfg = {
    "Nx": Nx,
    "Ny": Ny,
    "young": 1.0,
    "poisson": 0.3,
    "young_min": 1e-9,
    "penalty": 3.0,
    "r_min": 2,
}
vf_min = 0.2
vf_max = 0.5
n_problems = 10    # for the for loop 
debug_plot = False # set to True to visualize the problem
prob_factor = 100. # probability ratio of drawing nodes at the edges/middle of the domain


to_cfg = mtp.TopOptConfig(**topopt_cfg)
solver = mtp.solver.setup_solver_cvxopt(to_cfg)
domain_shape = (Nx, Ny)
key = jax.random.PRNGKey(0)

key, key_problem = jax.random.split(key)

#for i in range(n_problems):
j = 0
while j < n_problems:
    random_vf  = jax.random.uniform(key_problem, shape=(), 
                                    minval=vf_min, maxval=vf_max)

    problem = random_problem( width=Nx, height=Ny, target_vf=random_vf, 
                             debug_plot=debug_plot, prob_factor=prob_factor)
    ref_design = jnp.ones(domain_shape) * problem.target_vf
    gray_value_compliance = solver(ref_design, problem)
    print(gray_value_compliance)

    problem = eqx.tree_at(lambda state: state.reference_compliance,
                        problem,gray_value_compliance)

    if problem.reference_compliance != 0:
        print("Compliance: ", problem.reference_compliance)
        #save the problem with PICKLE????

        data = {'normals' : problem.normals, 
                'forces' : problem.forces,
                'target_vf' : problem.target_vf, 
                'reference_compliance' : problem.reference_compliance}

        np.savez(f"{data_path}/problem_{j:06d}.npz", **data)
        j += 1

    print(gray_value_compliance)
 