from typing import Optional, Union

import dataclasses

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

X, Y = 0, 1


@dataclasses.dataclass
class Problem:
    """Description of a topology optimization problem.

    Attributes:
      normals: float64 array of shape (width+1, height+1, 2) where a value of 1
        indicates a "fixed" coordinate, and 0 indicates no normal force.
      forces: float64 array of shape (width+1, height+1, 2) indicating external
        applied forces in the x and y directions.
      density: fraction of the design region that should be non-zero.
      mask: scalar or float64 array of shape (height, width) that is multiplied by
        the design mask before and after applying the blurring filters. Values of
        1 indicate regions where the material can be optimized; values of 0 are
        constrained to be empty.
      name: optional name of this problem.
      width: integer width of the domain.
      height: integer height of the domain.
      mirror_left: should the design be mirrored to the left when displayed?
      mirror_right: should the design be mirrored to the right when displayed?
    """
    normals: np.ndarray
    forces: np.ndarray
    density: float
    mask: Union[np.ndarray, float] = 1
    name: Optional[str] = None
    width: int = dataclasses.field(init=False)
    height: int = dataclasses.field(init=False)
    mirror_left: bool = dataclasses.field(init=False)
    mirror_right: bool = dataclasses.field(init=False)

    def __post_init__(self):
        self.width = self.normals.shape[0] - 1
        self.height = self.normals.shape[1] - 1

        if self.normals.shape != (self.width + 1, self.height + 1, 2):
            raise ValueError(f'normals has wrong shape: {self.normals.shape}')
        if self.forces.shape != (self.width + 1, self.height + 1, 2):
            raise ValueError(f'forces has wrong shape: {self.forces.shape}')
        if (isinstance(self.mask, np.ndarray)
                and self.mask.shape != (self.height, self.width)):
            raise ValueError(f'mask has wrong shape: {self.mask.shape}')

        self.mirror_left = (
            self.normals[0, :, X].all() and not self.normals[0, :, Y].all()
        )
        self.mirror_right = (
            self.normals[-1, :, X].all() and not self.normals[-1, :, Y].all()
        )


def random_nodes(n, height, width, mask, prob_factor=10., p_matrix=None,
                 r_scale=0.5):
    """_summary_f

    Parameters
    ----------
    n : _type_
        Number of nodes to generate
    height : _type_
        Domain height
    width : _type_
        Domain width
    mask : _type_
        Mask applied onto the domain
    prob_factor : _type_, optional
        Probability factor, by default 10.
    p_matrix : _type_, optional
        _description_, by default None
    r_scale : float, optional
        _description_, by default 0.5

    Returns
    -------
    _type_
        _description_
    """
    # Node grid shape
    shape = (width + 1, height + 1)
    n_max = shape[0] * shape[1]
    node_args = np.arange(n_max) # Node indices

    # Preallocate the nodal mask with zeros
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


def generate_random_2D_problem(width=60, height=60, density=0.5,
                   mask_prob=0.25,
                   debug_plot=False,
                   r_scale=0.5,
                   prob_factor=20.,):
    '''
    Generates a random problem with a random mask, random supports and random point loads

    Parameters
    ----------
    width : int, optional
        width of the domain. The default is 60.
    height : int, optional
        height of the domain. The default is 60.
    density : float, optional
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
        print("xy_node", xy_node.shape)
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

    return Problem(normals, forces, density, mask)


def mbb_beam(width=60, height=20, density=0.5):
    """Textbook beam example."""
    normals = np.zeros((width + 1, height + 1, 2))
    normals[-1, -1, Y] = 1
    normals[0, :, X] = 1

    forces = np.zeros((width + 1, height + 1, 2))
    forces[0, 0, Y] = -1

    return Problem(normals, forces, density)
