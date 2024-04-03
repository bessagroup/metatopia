import jax.numpy as jnp
import numpy as np
import cvxopt
import cvxopt.cholmod
import jax

from metatopia import TopOptConfig, Problem


def get_stiffness_matrix(young, poisson):
    # Element stiffness matrix
    e, nu = young, poisson
    k = np.array([
        1 / 2 - nu / 6,
        1 / 8 + nu / 8,
        -1 / 4 - nu / 12,
        -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12,
        -1 / 8 - nu / 8,
        nu / 6,
        1 / 8 - 3 * nu / 8,
    ])
    return (e / (1 - nu**2) * np.array([
        [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
        [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
        [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
        [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
        [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
        [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
        [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
        [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]],
    ]))


def young_modulus(x, E_0, E_min, p=3):
    return E_min + x**p * (E_0 - E_min)


def get_k(stiffness, ke):
    # Constructs a sparse stiffness matrix, k, for use in the displace function.
    Ny, Nx = stiffness.shape

    # get position of the nodes of each element in the stiffness matrix
    ely, elx = np.meshgrid(np.arange(Ny), np.arange(Nx))  # x, y coords
    ely, elx = ely.reshape(-1, 1), elx.reshape(-1, 1)

    n1 = (Ny + 1) * (elx + 0) + (ely + 0)
    n2 = (Ny + 1) * (elx + 1) + (ely + 0)
    n3 = (Ny + 1) * (elx + 1) + (ely + 1)
    n4 = (Ny + 1) * (elx + 0) + (ely + 1)
    edof = np.array([
        2 * n1,
        2 * n1 + 1,
        2 * n2,
        2 * n2 + 1,
        2 * n3,
        2 * n3 + 1,
        2 * n4,
        2 * n4 + 1,
    ])
    edof = edof.T[0]

    x_list = np.repeat(edof,
                        8)  # flat list pointer of each node in an element
    # flat list pointer of each node in elem
    y_list = np.tile(edof, 8).flatten()

    # make the stiffness matrix
    kd = stiffness.T.reshape(Nx * Ny, 1, 1)
    value_list = (kd * np.tile(ke, kd.shape)).flatten()
    return value_list, y_list, x_list


def inverse_permutation(indices):
    inverse_perm = np.zeros(len(indices), dtype=np.int64)
    # inverse_perm = inverse_perm.at[indices].set(
    #     np.arange(len(indices), dtype=np.int64))
    inverse_perm[indices] = np.arange(len(indices), dtype=np.int64)
    return inverse_perm


# @caching.ndarray_safe_lru_cache(1)
def _get_dof_indices(freedofs, fixdofs, k_xlist, k_ylist):
    index_map = inverse_permutation(np.concatenate([freedofs, fixdofs]))
    keep = np.isin(k_xlist, freedofs) & np.isin(k_ylist, freedofs)
    i = index_map[k_ylist][keep]
    j = index_map[k_xlist][keep]
    return index_map, keep, np.stack([i, j])


def displace_cvxopt(x_phys,
                    ke,
                    forces,
                    freedofs,
                    fixdofs,
                    *,
                    penalty=3,
                    E_min=1e-9,
                    E_0=1):
    # Displaces the load x using finite element techniques. The spsolve here
    # occupies the majority of this entire simulation's runtime.
    stiffness = young_modulus(x_phys, E_0, E_min, p=penalty)
    k_entries, k_ylist, k_xlist = get_k(stiffness, ke)

    index_map, keep, indices = _get_dof_indices(freedofs, fixdofs, k_ylist,
                                                k_xlist)
    # K = cvxopt.spmatrix(np.array(k_entries[np.array(keep)]), np.array(
    #    indices[0, :]), np.array(indices[1, :]))

    K = cvxopt.spmatrix(k_entries[keep], indices[0, :], indices[1, :])
    B = cvxopt.matrix(forces[freedofs])
    cvxopt.cholmod.linsolve(K, B)
    u_nonzero = np.array(B)
    u_values = np.concatenate([u_nonzero[:, 0], np.zeros(len(fixdofs))])

    return u_values[index_map]


def compliance(x_phys,
               u,
               ke,
               *,
               penalty=3,
               E_min=1e-9,
               E_0=1,
               elementwise=True):
    # index map
    Ny, Nx = x_phys.shape
    ely, elx = np.meshgrid(np.arange(Ny), np.arange(Nx))  # x, y coords

    # nodes
    n1 = (Ny + 1) * (elx + 0) + (ely + 0)
    n2 = (Ny + 1) * (elx + 1) + (ely + 0)
    n3 = (Ny + 1) * (elx + 1) + (ely + 1)
    n4 = (Ny + 1) * (elx + 0) + (ely + 1)
    all_ixs = np.array([
        2 * n1,
        2 * n1 + 1,
        2 * n2,
        2 * n2 + 1,
        2 * n3,
        2 * n3 + 1,
        2 * n4,
        2 * n4 + 1,
    ])

    # select from u matrix
    u_selected = u[all_ixs]

    # compute x^penalty * U.T @ ke @ U in a vectorized way
    ke_u = np.einsum("ij,jkl->ikl", ke, u_selected)
    ce = np.einsum("ijk,ijk->jk", u_selected, ke_u)
    return ce.T


def setup_problem_solver_cvxopt(cfg: TopOptConfig):
    # Unpack the configuration
    Nx, Ny = cfg.Nx, cfg.Ny
    young, young_min, poisson = cfg.young, cfg.young_min, cfg.poisson
    p = cfg.penalty

    # Create the element stiffness matrix
    ke = get_stiffness_matrix(young, poisson)

    def compliance_loss_cvxopt(x_np, freedofs, fixdofs, forces):
        """Objective function (compliance) for topology optimization."""
        u = displace_cvxopt(
            x_np,
            ke,
            forces,
            freedofs,
            fixdofs,
            penalty=p,
            E_min=young_min,
            E_0=young,
        )

        ce = compliance(x_np,
                        u,
                        ke,
                        penalty=p,
                        E_min=young_min,
                        E_0=young)
        return ce

    def get_loss_fn(problem: Problem):
        """
        Returns JAX function for compliance,
        supports jitting, and AD

        """
        # Preprocess the inputs
        forces = problem.forces.flatten()
        normals = problem.normals.flatten()

        fixdofs = np.flatnonzero(normals.ravel())
        alldofs = np.arange(2 * (Nx + 1) * (Ny + 1))
        freedofs = np.sort(list(set(alldofs) - set(fixdofs)))

        @jax.custom_jvp
        def compliance_fn(x):
            def _compliance_loss(x):
                return compliance_loss_cvxopt(x, freedofs, fixdofs,
                                              forces).astype(x.dtype)

            # Define the expected shape & dtype of output.
            result_shape_dtype = jax.ShapeDtypeStruct(
                shape=jnp.broadcast_shapes(x.shape), dtype=x.dtype)
            return jax.pure_callback(_compliance_loss,
                                     result_shape_dtype,
                                     x,
                                     vectorized=True)

        @compliance_fn.defjvp
        def f_jvp(primals, tangents):
            (x, ) = primals
            (v, ) = tangents
            ce = compliance_fn(x)
            return ce, ce

        @jax.custom_vjp
        def compliance_loss_jax(x):
            ce = compliance_fn(x)
            E_min = cfg.young_min
            E_0 = cfg.young
            p = cfg.penalty
            c = ce * (E_min + x**(p) * (E_0 - E_min))
            return jnp.sum(c)

        def compliance_fwd(x):
            ce = compliance_fn(x)
            E_min = cfg.young_min
            E_0 = cfg.young
            p = cfg.penalty
            c = ce * (E_min + x**(p) * (E_0 - E_min))
            return jnp.sum(c), (x, ce)

        def compliance_bwd(res, g):
            x, ce = res
            E_min = cfg.young_min
            E_0 = cfg.young
            p = cfg.penalty
            c = -ce * p * (x**(p - 1) * (E_0 - E_min))
            return (c, )

        compliance_loss_jax.defvjp(compliance_fwd, compliance_bwd)
        return compliance_loss_jax

    return get_loss_fn
