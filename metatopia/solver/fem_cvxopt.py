import jax.numpy as jnp
import numpy as onp
import cvxopt
import cvxopt.cholmod
import jax 

def get_stiffness_matrix(young, poisson):
    # Element stiffness matrix
    e, nu = young, poisson
    k = onp.array([1/2-nu/6, 1/8+nu/8, -1/4-nu/12, -1/8+3*nu/8,
                  -1/4+nu/12, -1/8-nu/8, nu/6, 1/8-3*nu/8])
    return e/(1-nu**2)*onp.array([[k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
                                 [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
                                 [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
                                 [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
                                 [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
                                 [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
                                 [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
                                 [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]]
                                 ])


def young_modulus(x, e_0, e_min, p=3):
    return e_min + x ** p * (e_0 - e_min)

def get_k(stiffness, ke):
    # Constructs a sparse stiffness matrix, k, for use in the displace function.
    nely, nelx = stiffness.shape

    # get position of the nodes of each element in the stiffness matrix
    ely, elx = onp.meshgrid(onp.arange(nely), onp.arange(nelx))  # x, y coords
    ely, elx = ely.reshape(-1, 1), elx.reshape(-1, 1)

    n1 = (nely+1)*(elx+0) + (ely+0)
    n2 = (nely+1)*(elx+1) + (ely+0)
    n3 = (nely+1)*(elx+1) + (ely+1)
    n4 = (nely+1)*(elx+0) + (ely+1)
    edof = onp.array([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n3, 2*n3+1, 2*n4, 2*n4+1])
    edof = edof.T[0]

    x_list = onp.repeat(edof, 8)  # flat list pointer of each node in an element
    # flat list pointer of each node in elem
    y_list = onp.tile(edof, 8).flatten()

    # make the stiffness matrix
    kd = stiffness.T.reshape(nelx*nely, 1, 1)
    value_list = (kd * onp.tile(ke, kd.shape)).flatten()
    return value_list, y_list, x_list


def inverse_permutation(indices):
    inverse_perm = onp.zeros(len(indices), dtype=onp.int64)
    # inverse_perm = inverse_perm.at[indices].set(
    #     np.arange(len(indices), dtype=np.int64))
    inverse_perm[indices] = onp.arange(len(indices), dtype=onp.int64)
    return inverse_perm


# @caching.ndarray_safe_lru_cache(1)
def _get_dof_indices(freedofs, fixdofs, k_xlist, k_ylist):
    index_map = inverse_permutation(
        onp.concatenate([freedofs, fixdofs]))
    keep = onp.isin(k_xlist, freedofs) & onp.isin(k_ylist, freedofs)
    i = index_map[k_ylist][keep]
    j = index_map[k_xlist][keep]
    return index_map, keep, onp.stack([i, j])





def displace_cvxopt(x_phys, ke, forces, freedofs, fixdofs, *,
                    penal=3, e_min=1e-9, e_0=1):
    # Displaces the load x using finite element techniques. The spsolve here
    # occupies the majority of this entire simulation's runtime.
    stiffness = young_modulus(x_phys, e_0, e_min, p=penal)
    k_entries, k_ylist, k_xlist = get_k(stiffness, ke)

    index_map, keep, indices = _get_dof_indices(
        freedofs, fixdofs, k_ylist, k_xlist
    )
    # K = cvxopt.spmatrix(onp.array(k_entries[onp.array(keep)]), onp.array(
    #    indices[0, :]), onp.array(indices[1, :]))

    K = cvxopt.spmatrix(k_entries[keep], indices[0, :], indices[1, :])
    B = cvxopt.matrix(forces[freedofs])
    cvxopt.cholmod.linsolve(K, B)
    u_nonzero = onp.array(B)
    u_values = onp.concatenate([u_nonzero[:, 0], onp.zeros(len(fixdofs))])

    return u_values[index_map]


def compliance(x_phys, u, ke, *, penal=3, e_min=1e-9, e_0=1, elementwise=True):
    # index map
    nely, nelx = x_phys.shape
    ely, elx = onp.meshgrid(onp.arange(nely), onp.arange(nelx))  # x, y coords

    # nodes
    n1 = (nely+1)*(elx+0) + (ely+0)
    n2 = (nely+1)*(elx+1) + (ely+0)
    n3 = (nely+1)*(elx+1) + (ely+1)
    n4 = (nely+1)*(elx+0) + (ely+1)
    all_ixs = onp.array([2*n1, 2*n1+1, 2*n2, 2*n2+1,
                       2*n3, 2*n3+1, 2*n4, 2*n4+1])

    # select from u matrix
    u_selected = u[all_ixs]

    # compute x^penal * U.T @ ke @ U in a vectorized way
    ke_u = onp.einsum('ij,jkl->ikl', ke, u_selected)
    ce = onp.einsum('ijk,ijk->jk', u_selected, ke_u)
    return ce.T

def setup_problem_solver_cvxopt(nelx, nely,
                                young=1.0,
                                poisson=0.3,
                                penal=3.0,
                                young_min=1e-9,):

    args = {
        # material properties
        'young': young,
        'young_min': young_min,
        'poisson': poisson,
        'g': 0,
        'nelx': nelx,
        'nely': nely,
        'mask': 1,
        # 'freedofs': freedofs,
        # 'fixdofs': fixdofs,
        # 'forces': forces,
        'penal': penal,
    }
    ke = get_stiffness_matrix(young, poisson)

    def compliance_loss_cvxopt(x_np, freedofs, fixdofs, forces):
        # , volume_contraint=True, cone_filter=True):
        """Objective function (compliance) for topology optimization."""
        u = displace_cvxopt(x_np, ke, forces,
                            freedofs, fixdofs,
                            penal=penal,
                            e_min=young_min,
                            e_0=young)

        ce = compliance(x_np, u, ke, penal=penal, e_min=young_min, e_0=young)
        return ce

    def get_loss(forces, normals):
        '''
        Returns JAX function for compliance,
        supports jitting, and AD

        '''
        fixdofs = onp.flatnonzero(normals.ravel())
        alldofs = onp.arange(2 * (nelx + 1) * (nely + 1))
        freedofs = onp.sort(list(set(alldofs) - set(fixdofs)))

        @jax.custom_jvp
        def compliance_fn(x):
            def _compliance_loss(x): return compliance_loss_cvxopt(
                x, freedofs, fixdofs, forces).astype(x.dtype)

            # Define the expected shape & dtype of output.
            result_shape_dtype = jax.ShapeDtypeStruct(
                shape=jnp.broadcast_shapes(x.shape),
                dtype=x.dtype)
            return jax.pure_callback(_compliance_loss, result_shape_dtype, x, vectorized=True)

        @compliance_fn.defjvp
        def f_jvp(primals, tangents):
            x,  = primals
            v,  = tangents
            ce = compliance_fn(x)
            return ce, ce

        @jax.custom_vjp
        def compliance_loss_jax(x):
            ce = compliance_fn(x)
            e_min = args['young_min']
            e_0 = args['young']
            penal = args['penal']
            c = ce * (e_min + x ** (penal) * (e_0 - e_min))
            return jnp.sum(c)

        def compliance_fwd(x):
            ce = compliance_fn(x)
            e_min = args['young_min']
            e_0 = args['young']
            penal = args['penal']
            c = ce * (e_min + x ** (penal) * (e_0 - e_min))
            return jnp.sum(c), (x, ce)

        def compliance_bwd(res, g):
            x, ce = res
            e_min = args['young_min']
            e_0 = args['young']
            penal = args['penal']
            c = -ce * penal * (x ** (penal-1) * (e_0 - e_min))
            return (c, )

        compliance_loss_jax.defvjp(compliance_fwd, compliance_bwd)
        return compliance_loss_jax

    return get_loss
