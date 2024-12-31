"""CVXOPT throws Typeerror: buffer format when not using float64"""
import cvxopt
import cvxopt.cholmod
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig
from functools import partial


def get_elem_stiffness_matrix(young, poisson, Lx, Ly, Nx, Ny):
    """Obtain the stiffness matrix for a single element.

    Assumes a 2D plane stress problem with Quad4 elements.  
    """
    H = Ly / Ny
    W = Lx / Nx
    # Element stiffness matrix (scaled)
    E, nu = young, poisson
    k = np.array(
        [
            12 * H**2 - 6 * W**2 * nu + 6 * W**2,
            4.5 * H * W * (1 + nu),
            -12 * H**2 - 3 * W**2 * nu + 3 * W**2,
            36 * H * W * (-0.125 + 0.375 * nu),
            -6 * H**2 + 3 * W**2 * nu - 3 * W**2,
            -4.5 * H * W * (1 + nu),
            6 * H**2 + 6 * W**2 * nu - 6 * W**2,
            36 * H * W * (0.125 - 0.375 * nu),
        ]
    )
    return (
        E
        / (36 * W * H * (1 - nu**2))
        * np.array(
            [
                [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
                [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
                [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
                [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
                [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
                [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
                [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
                [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]],
            ]
        )
    )


def young_modulus(x, E_0, E_min, p=3.0):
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
    edof = np.array(
        [
            2 * n1,
            2 * n1 + 1,
            2 * n2,
            2 * n2 + 1,
            2 * n3,
            2 * n3 + 1,
            2 * n4,
            2 * n4 + 1,
        ]
    )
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


def displace_cvxopt(
    x_phys, ke, forces, freedofs, fixdofs, *, penalty=3, E_min=1e-9, E_0=1.0
):
    # Displaces the load x using finite element techniques. The spsolve here
    # occupies the majority of this entire simulation's runtime.
    stiffness = young_modulus(x_phys, E_0, E_min, p=penalty)
    k_entries, k_ylist, k_xlist = get_k(stiffness, ke)

    index_map, keep, indices = _get_dof_indices(
        freedofs, fixdofs, k_ylist, k_xlist
    )

    K = cvxopt.spmatrix(k_entries[keep], indices[0, :], indices[1, :])
    B = cvxopt.matrix(forces[freedofs])

    cvxopt.cholmod.linsolve(K, B)
    u_nonzero = np.array(B)
    u_values = np.concatenate([u_nonzero[:, 0], np.zeros(len(fixdofs))])

    return u_values[index_map]


def compliance(Ny, Nx, u, ke):
    """Computes un-scaled compliance of the structure.

    c(x) = \Sum_{e=1}^{Nx*Ny} u^T @ ke @ u 
         = \Sum_{e=1}^{Nx*Ny} E(xe) u^T @ ke0 @ u

    This function calculates u^T @ ke0 @ u for each element.
    """
    # TODO: Cant this just be F @ u?
    # index map
    # Ny, Nx = x_phys.shape
    ely, elx = np.meshgrid(np.arange(Ny), np.arange(Nx))  # x, y coords

    # nodes
    n1 = (Ny + 1) * (elx + 0) + (ely + 0)
    n2 = (Ny + 1) * (elx + 1) + (ely + 0)
    n3 = (Ny + 1) * (elx + 1) + (ely + 1)
    n4 = (Ny + 1) * (elx + 0) + (ely + 1)

    all_ixs = np.array(
        [
            2 * n1,
            2 * n1 + 1,
            2 * n2,
            2 * n2 + 1,
            2 * n3,
            2 * n3 + 1,
            2 * n4,
            2 * n4 + 1,
        ]
    )

    # select from u matrix
    u_selected = u[all_ixs]

    # compute U.T @ ke @ U in a vectorized way
    ke_u = np.einsum("ij,jkl->ikl", ke, u_selected)
    ce = np.einsum("ijk,ijk->jk", u_selected, ke_u)
    return ce.T  # This is elementwise compliances [same shape as x_phys]


def setup_solver_cvxopt(cfg: DictConfig):
    # Create the element stiffness matrix
    ke = get_elem_stiffness_matrix(
        cfg.young, cfg.poisson, cfg.Lx, cfg.Ly, cfg.Nx, cfg.Ny)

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
        Ny, Nx = x.shape
        ce = compliance(Ny, Nx, u, ke)

        return ce

    @jax.custom_jvp
    def compliance_fn(x, problem):
        def _compliance_fn_host(x, normals, forces, id):
            try:
                result = compliance_fn_cvxopt(x, normals, forces)
            except ArithmeticError:
                # Skip the result if there is an error
                result = np.zeros_like(x)
                print(
                    f"Skipping problem {id} due to arithmetic error",
                )

            return result.astype(x.dtype)

        result_shape_dtypes = jax.ShapeDtypeStruct(
            jnp.broadcast_shapes(x.shape), x.dtype
        )

        return jax.pure_callback(
            _compliance_fn_host,
            result_shape_dtypes,
            x,
            problem["normals"],
            problem["forces"],
            problem["id"],
            vectorized=False,
        )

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

    def simp(x):
        return E_min + x ** (p) * (E_0 - E_min)

    @jax.custom_vjp  # TODO: Convert to custom_jvp
    def compliance_loss_jax(x, problem):
        ce = compliance_fn(x, problem)
        c = ce * simp(x)  # SIMP law
        return jnp.sum(c)

    def compliance_fwd(x, problem):
        ce = compliance_fn(x, problem)
        c = ce * simp(x)
        return jnp.sum(c), (x, ce)

    def compliance_bwd(res, g):  # TODO: This is incorrect
        x, ce = res
        c = -ce * p * (x ** (p - 1) * (E_0 - E_min))
        return (c, None)

    compliance_loss_jax.defvjp(compliance_fwd, compliance_bwd)
    return compliance_loss_jax


########### TESTING a new solver ################

def setup_solver_cvx_opt_ad_wrapped(cfg: DictConfig,
                                    with_jvp: bool = False):
    """Returns a function that computes the compliance.

    Args:
    -----
    cfg: DictConfig
        Configuration for the solver.
    with_jvp: bool
        Whether to use JVP rules or not. If yes, assumes that the
        compliance is calculated from the unscaled element-wise compliance
        by first scaling with SIMP and then summing them up.

    Returns:
    --------
    total_compliance: Callable
        A function that computes the total compliance of the structure.
        Signature: total_compliance(x_filtered, problem, penalty)
        where x_filtered is the filtered design variable, problem is the
        problem dictionary and penalty is the SIMP penalty.

    NOTE:
    -----
    1. CVXOPT needs float64 for the calculations.
    2. The JVP rule has been written for a part of the computational graph, 
        assuming how the rest of the graph looks like. This is a bit of a hack.
        a. For rho ----> c, we know dc/drho, the total derivative.
                 = -ce * p * (x ** (p - 1) * (E_0 - E_min))
        b. If rho ---> ce and ce, rho ---> c, then we can calculate
            partial derivatives of c w.r.t rho and ce.
        c. Thus, the total derivative should be teh same whether we choose
            the first comp graph or the second. Thus, we can find,
            the jacobian of ce w.r.t rho.
    """
    # Get details from config
    young_mod, young_min, poisson, Nx, Ny, Lx, Ly = (
        cfg.young, cfg.young_min, cfg.poisson, cfg.Nx, cfg.Ny, cfg.Lx, cfg.Ly)
    # prereqs for compliance calculation
    ke = get_elem_stiffness_matrix(young_mod, poisson, Lx, Ly, Nx, Ny)

    # Host-side calculations involving cvxopt
    def _elem_unscaled_comp_cvxopt(x, normals, forces, penalty):
        """Computes the compliance using cvxopt.

        Completely blackbox.
        """
        x = np.asarray(x)
        normals = np.ravel(normals)
        forces = np.ravel(forces)
        penalty = np.asarray(penalty)
        fixdofs = np.flatnonzero(normals.ravel())
        alldofs = np.arange(2 * (Nx + 1) * (Ny + 1))
        freedofs = np.sort(list(set(alldofs) - set(fixdofs)))
        u = displace_cvxopt(
            x,
            ke,
            forces,
            freedofs,
            fixdofs,
            penalty=penalty,
            E_min=young_min,
            E_0=young_mod)
        ce = compliance(Ny, Nx, u, ke)
        return ce

    # Wrap host-side with pure_callback
    @partial(jax.custom_jvp, nondiff_argnums=(1,))
    def elem_unscaled_comp(x, problem, penalty):
        """Returns a pure_callback compliant function for compliance."""

        def _elem_unscaled_comp_with_error_catch(x, normals, forces, id, penalty):  # noqa
            try:
                result = _elem_unscaled_comp_cvxopt(
                    x, normals, forces, penalty)
            except ArithmeticError:
                result = np.zeros_like(x)
                print(f"Skipping problem {id} due to arithmetic error")
            return result.astype(x.dtype)

        result_shape_dtypes = jax.ShapeDtypeStruct(
            jnp.broadcast_shapes(x.shape), x.dtype)
        ce = jax.pure_callback(
            _elem_unscaled_comp_with_error_catch,
            result_shape_dtypes,
            x,
            problem["normals"],
            problem["forces"],
            problem["id"],
            penalty,
            vectorized=False)
        return ce

    # Define JVP rule
    @elem_unscaled_comp.defjvp
    def elem_unscaled_comp_jvp(problem, primals, tangents):
        (x, penalty) = primals
        (x_dot, p_dot) = tangents
        # Calculate primals output
        ce = elem_unscaled_comp(x, problem, penalty)
        # Calculate tangents output
        # a.1 get partial derivatives of compliance

        def _total_compliance(ce, x, p):
            scaled_ce = young_modulus(x, young_mod, young_min, p) * ce
            return jnp.sum(scaled_ce)

        part_c_ce, part_c_x, part_c_p = jax.grad(
            _total_compliance, (0, 1, 2))(ce, x, penalty)
        # a.2 Get total derivative
        dc_dx = -ce * penalty * \
            x**(penalty - 1) * (young_mod - young_min)
        dc_dp_e = -ce * (x**penalty) * \
            (young_mod - young_min) * jnp.log(x)

        # a. tangent from x_dot
        Jvp_xdot = ((dc_dx - part_c_x) / part_c_ce) * x_dot
        # b. tangent from p_dot
        # Jvp_pdot = ((dc_dp - part_c_p) / part_c_ce) * p_dot
        Jvp_pdot = (2 * dc_dp_e / part_c_ce) * p_dot
        ce_dot = Jvp_pdot + Jvp_xdot
        return ce, ce_dot

    if with_jvp:
        def total_compliance(x_filtered, problem, penalty):
            ce = elem_unscaled_comp(x_filtered, problem, penalty)
            ce_scaled = young_modulus(
                x_filtered, young_mod, young_min, penalty) * ce
            return jnp.sum(ce_scaled)
    else:
        @jax.custom_vjp
        def total_compliance(x_filtered, problem, penalty):
            ce = elem_unscaled_comp(x_filtered, problem, penalty)
            # E(x_e) * ce
            c = young_modulus(x_filtered, young_mod, young_min, penalty) * ce
            return jnp.sum(c)

        def total_compliance_forward(x_filtered, problem, penalty):
            ce = elem_unscaled_comp(x_filtered, problem, penalty)
            c = young_modulus(x_filtered, young_mod, young_min, penalty) * ce
            return jnp.sum(c), (ce, x_filtered, penalty)

        def total_compliance_backward(res, g):
            ce, x_filtered, penalty = res
            dcdx = -ce * penalty * \
                x_filtered**(penalty - 1) * (young_mod - young_min)
            dcdp = -ce * (x_filtered**penalty) * \
                (young_mod - young_min) * jnp.log(x_filtered)
            return (dcdx * g, None, jnp.sum(dcdp) * g)

        total_compliance.defvjp(
            total_compliance_forward, total_compliance_backward)

    return total_compliance


# Forlater


def setup_solver_cvxopt_elementwise(cfg: DictConfig):
    """
    This solver only has forward mode implemented but returns strain energies
    instead of just compliance. Used for generating the dataset.
    """
    # Create the element stiffness matrix
    ke = get_elem_stiffness_matrix(
        cfg.young, cfg.poisson, cfg.Lx, cfg.Ly, cfg.Nx, cfg.Ny
    )

    def compliance_fn_elementwise(x, normals, forces):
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
        ce = compliance(x, u, ke)
        return ce

    def compliance_fn(x, problem):
        def _compliance_fn_host(x, normals, forces, id):
            try:
                result = compliance_fn_elementwise(x, normals, forces)
            except ArithmeticError:
                result = np.zeros_like(x)
                print(
                    f"Skipping problem {id} due to arithmetic error",
                )

            return result

        result_shape_dtypes = jax.ShapeDtypeStruct(
            jnp.broadcast_shapes(x.shape), x.dtype
        )

        return jax.pure_callback(
            _compliance_fn_host,
            result_shape_dtypes,
            x,
            problem["normals"],
            problem["forces"],
            problem["id"],
            vectorized=False,
        )

        # Variables aliases

    E_min = cfg.young_min
    E_0 = cfg.young
    p = cfg.penalty

    def simp(x): return E_min + x ** (p) * (E_0 - E_min)

    def compliance_loss_elementwise(x, problem):
        ce = compliance_fn(x, problem)
        c = ce * simp(x)  # SIMP law
        return jnp.sum(c), ce

    return compliance_loss_elementwise


# test some functions

if __name__ == "__main__":
    # enabel x64 for CVXOPT
    jax.config.update("jax_enable_x64", True)
    from metatopia.dataset import mbb_beam
    # create a dictconfig for testing
    cfg = DictConfig(
        {
            "young": 1.0,
            "poisson": 0.3,
            "Nx": 4,
            "Ny": 2,
            "Lx": 2,
            "Ly": 1,
            "penalty": 3.0,
            "young_min": 1e-9,
            "volfrac": 0.3,
        }
    )
    problem_sample = mbb_beam(width=cfg.Nx, height=cfg.Ny,
                              target_vf=cfg.volfrac)
    x_filtered = jnp.ones((cfg.Ny, cfg.Nx)) * cfg.volfrac
    # get the solver
    compliance_loss_fn = setup_solver_cvxopt_test(cfg)

    # # test the compliance loss
    comp_val = compliance_loss_fn(x_filtered, problem_sample, cfg.penalty)
    # print(comp_val)
    # # Check the gradient
    grad_x = jax.grad(compliance_loss_fn, argnums=0)(
        x_filtered, problem_sample, cfg.penalty)
    # print(grad_x)
    # # Check grad w.rt penalty
    # grad_p = jax.grad(compliance_loss_fn, argnums=2)(
    #     x_filtered, problem_sample, cfg.penalty)
    # print(grad_p)

    # Chck using finite difference
    from jax.test_util import check_grads
    def comp_fn_x(p): return compliance_loss_fn(x_filtered, problem_sample, p)
    check_grads(comp_fn_x, (cfg.penalty, ),
                order=1, modes=["rev"])
