import numpy as np
import scipy
try:
    import sksparse.cholmod
    HAS_CHOLMOD = True
except ImportError:
    import warnings
    warnings.warn(
        'sksparse.cholmod not installed. Falling back to SciPy/SuperLU, but '
        'simulations will be about twice as slow.')
    HAS_CHOLMOD = False


def get_stiffness_matrix(young, poisson):
    # Element stiffness matrix
    e, nu = young, poisson
    k = np.array([1/2-nu/6, 1/8+nu/8, -1/4-nu/12, -1/8+3*nu/8,
                  -1/4+nu/12, -1/8-nu/8, nu/6, 1/8-3*nu/8])
    ke = e/(1-nu**2)*np.array([[k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
                               [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
                               [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
                               [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
                               [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
                               [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
                               [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
                               [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]]
                               ])
    return ke


def inverse_permutation(indices):
    inverse_perm = np.zeros(len(indices), dtype=np.int64)
    inverse_perm[indices] = np.arange(len(indices), dtype=np.int64)
    return inverse_perm


def _get_dof_indices(freedofs, fixdofs, k_xlist, k_ylist):
    index_map = inverse_permutation(
        np.concatenate([freedofs, fixdofs]))
    # index_map = inverse_permutation(np.concatenate([np.sort(freedofs), np.sort(fixdofs)]))
    keep = np.isin(k_xlist, freedofs) & np.isin(k_ylist, freedofs)
    i = index_map[k_ylist][keep]
    j = index_map[k_xlist][keep]
    return index_map, keep, np.stack([i, j])


def _get_solver(a_entries, a_indices, size, sym_pos):
    """Get a solver for applying the desired matrix factorization."""
    # A cache size of one is sufficient to avoid re-computing the factorization in
    # the backwawrds pass.
    a = scipy.sparse.coo_matrix(
        (a_entries, a_indices), shape=(size,)*2).tocsc()
    if sym_pos and HAS_CHOLMOD:
        return sksparse.cholmod.cholesky(a).solve_A
    else:
        # could also use scikits.umfpack.splu
        # should be about twice as slow as the cholesky
        return scipy.sparse.linalg.splu(a).solve


def solve_coo(a_entries, a_indices, b, sym_pos=False):
    """Solve a sparse system of linear equations.

    Args:
      a_entries: numpy array with shape (num_zeros,) giving values for non-zero
        matrix entries.
      a_indices: numpy array with shape (2, num_zeros) giving x and y indices for
        non-zero matrix entries.
      b: 1d numpy array specifying the right hand side of the equation.
      sym_pos: is the matrix guaranteed to be positive-definite?

    Returns:
      1d numpy array corresponding to the solution of a*x=b.
    """
    solver = _get_solver(a_entries, a_indices, b.size, sym_pos)
    return solver(b)


def displace(x_phys, ke, forces, freedofs, fixdofs, *,
             penal=3, e_min=1e-9, e_0=1):
    # Displaces the load x using finite element techniques. The spsolve here
    # occupies the majority of this entire simulation's runtime.
    stiffness = young_modulus(x_phys, e_0, e_min, p=penal)
    k_entries, k_ylist, k_xlist = get_k(stiffness, ke)

    index_map, keep, indices = _get_dof_indices(
        freedofs, fixdofs, k_ylist, k_xlist
    )
    u_nonzero = solve_coo(k_entries[keep], indices, forces[freedofs],
                          sym_pos=True)
    u_values = np.concatenate([u_nonzero, np.zeros(len(fixdofs))])

    return u_values[index_map]


def get_k(stiffness, ke):
    # Constructs a sparse stiffness matrix, k, for use in the displace function.
    nely, nelx = stiffness.shape

    # get position of the nodes of each element in the stiffness matrix
    ely, elx = np.meshgrid(range(nely), range(nelx))  # x, y coords
    ely, elx = ely.reshape(-1, 1), elx.reshape(-1, 1)

    n1 = (nely+1)*(elx+0) + (ely+0)
    n2 = (nely+1)*(elx+1) + (ely+0)
    n3 = (nely+1)*(elx+1) + (ely+1)
    n4 = (nely+1)*(elx+0) + (ely+1)
    edof = np.array([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n3, 2*n3+1, 2*n4, 2*n4+1])
    edof = edof.T[0]

    x_list = np.repeat(edof, 8)  # flat list pointer of each node in an element
    # flat list pointer of each node in elem
    y_list = np.tile(edof, 8).flatten()

    # make the stiffness matrix
    kd = stiffness.T.reshape(nelx*nely, 1, 1)
    value_list = (kd * np.tile(ke, kd.shape)).flatten()
    return value_list, y_list, x_list


def young_modulus(x, e_0, e_min, p=3):
    return e_min + x ** p * (e_0 - e_min)


def compliance(x_phys, u, ke, *, penal=3, e_min=1e-9, e_0=1):
    # Calculates the compliance
    # Read about how this was vectorized here:
    # https://colab.research.google.com/drive/1PE-otq5hAMMi_q9dC6DkRvf2xzVhWVQ4

    # index map
    nely, nelx = x_phys.shape
    ely, elx = np.meshgrid(range(nely), range(nelx))  # x, y coords

    # nodes
    n1 = (nely+1)*(elx+0) + (ely+0)
    n2 = (nely+1)*(elx+1) + (ely+0)
    n3 = (nely+1)*(elx+1) + (ely+1)
    n4 = (nely+1)*(elx+0) + (ely+1)
    all_ixs = np.array([2*n1, 2*n1+1, 2*n2, 2*n2+1,
                       2*n3, 2*n3+1, 2*n4, 2*n4+1])

    # select from u matrix
    u_selected = u[all_ixs]

    # compute x^penal * U.T @ ke @ U in a vectorized way
    ke_u = np.einsum('ij,jkl->ikl', ke, u_selected)
    ce = np.einsum('ijk,ijk->jk', u_selected, ke_u)
    C = young_modulus(x_phys, e_0, e_min, p=penal) * ce.T
    return np.sum(C)


def default_args():
    # select the degrees of freedom
    nely = 2
    nelx = 3

    left_wall = list(range(0, 2*(nely+1), 2))
    right_corner = [2*(nelx+1)*(nely+1)-1]
    fixdofs = np.asarray(left_wall + right_corner)
    alldofs = np.arange(2*(nely+1)*(nelx+1))
    freedofs = np.asarray(list(set(alldofs) - set(fixdofs)))

    forces = np.zeros(2*(nely+1)*(nelx+1))
    forces[1] = -1.0

    return {'young': 1,     # material properties
            'young_min': 1e-9,
            'poisson': 0.3,
            'g': 0,  # force of gravity
            'volfrac': 0.5,  # constraints
            'nelx': nelx,     # input parameters
            'nely': nely,
            'freedofs': freedofs,
            'fixdofs': fixdofs,
            'forces': forces,
            'mask': 1,
            'penal': 3.0,
            'rmin': 2.0,
            'opt_steps': 50,
            'filter_width': 2,
            'step_size': 0.5,
            'name': 'truss'}


if __name__ == "__main__":
    args = default_args()
    kwargs = dict(penal=args['penal'],
                  e_min=args['young_min'], e_0=args['young'])
    x_phys = np.ones((args['nely'], args['nelx'])) * \
        args['volfrac']  # init mass
    ke = get_stiffness_matrix(
        args['young'], args['poisson'])  # stiffness matrix
    forces = args['forces']
    u = displace(
        x_phys, ke, forces, args['freedofs'], args['fixdofs'], **kwargs)
    c = compliance(x_phys, u, ke, **kwargs)
