import jax.numpy as jnp
import numpy as np
import cvxopt
import cvxopt.cholmod
import jax

from metatopia import TopOptConfig, Problem


def get_stiffness_matrix(young, poisson):
    # Element stiffness matrix
    E, nu = young, poisson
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
    return (E / (1 - nu**2) * np.array([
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

    x_list = np.repeat(edof, 8)  # flat list pointer of each node in an element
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

    # Explicit casting is needed when using JAX version > 0.4.25
    # indices = np.asarray(indices)
    # k_entries = np.asarray(k_entries)
    # forces = np.asarray(forces)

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


def setup_solver_cvxopt(cfg: TopOptConfig):
    # Create the element stiffness matrix
    ke = get_stiffness_matrix(cfg.young, cfg.poisson)

    def compliance_fn_cvxopt(x, normals, forces):
        x = np.asarray(x)

        normals = np.ravel(normals)
        forces = np.ravel(forces)
        fixdofs = np.flatnonzero(normals.ravel())
        alldofs = np.arange(2 * (cfg.Nx + 1) * (cfg.Ny + 1))
        freedofs = np.sort(list(set(alldofs) - set(fixdofs)))

        u = displace_cvxopt(
            x,
            ke,
            forces,
            freedofs,
            fixdofs,
            penalty=cfg.penalty,
            E_min=cfg.young_min,
            E_0=cfg.young,
        )

        ce = compliance(x,
                        u,
                        ke,
                        penalty=cfg.penalty,
                        E_min=cfg.young_min,
                        E_0=cfg.young)

        return ce

    @jax.custom_jvp
    def compliance_fn(x, problem):
        # This basically a complicated partial function
        def _compliance_fn_host(x, normals, forces):
            try:
                result = compliance_fn_cvxopt(x, normals, forces)
            except ArithmeticError:
                # Skip the result if there is an error
                # [NOTE] What would be a good substitute value?
                result = np.zeros_like(x)
                print("ArithmeticError in compliance_fn_cvxopt. Skipping.")

            return result.astype(x.dtype)

        result_shape_dtypes = jax.ShapeDtypeStruct(
            jnp.broadcast_shapes(x.shape), x.dtype)

        return jax.pure_callback(_compliance_fn_host,
                                 result_shape_dtypes,
                                 x,
                                 problem.normals,
                                 problem.forces,
                                 vectorized=False)

    @compliance_fn.defjvp
    def f_jvp(primals, tangents):
        (x, problem) = primals
        (x_dot, p_dot) = tangents
        ce = compliance_fn(x, problem)  # Primal out
        return ce, ce

    # Variables aliases
    E_min = cfg.young_min
    E_0 = cfg.young
    p = cfg.penalty

    simp = lambda x: E_min + x**(p) * (E_0 - E_min)

    @jax.custom_vjp
    def compliance_loss_jax(x, problem):
        ce = compliance_fn(x, problem)
        c = ce * simp(x)  # SIMP law
        return jnp.sum(c)

    def compliance_fwd(x, problem):
        ce = compliance_fn(x, problem)
        c = ce * simp(x)
        return jnp.sum(c), (x, ce)

    def compliance_bwd(res, g):
        x, ce = res
        E_min = cfg.young_min
        E_0 = cfg.young
        p = cfg.penalty
        c = -ce * p * (x**(p - 1) * (E_0 - E_min))
        # For problem, we have zero cotangents,
        return (c, None)

    compliance_loss_jax.defvjp(compliance_fwd, compliance_bwd)
    return compliance_loss_jax
