import jax 
import jax.numpy as jnp
import equinox as eqx
import time
import matplotlib.pyplot as plt

from metatopia.solver.fem_cvxopt import setup_problem_solver_cvxopt
from metatopia.solver.problems import mbb_beam
from metatopia.solver.topopt_utils import get_filters, Siren 

jax.config.update("jax_enable_x64", True)

nelx, nely = 64, 64
volfrac = 0.5
rmin = 2

filter_args = {
    'nelx': nelx,
    'nely': nely,
    'volfrac': volfrac,
    'rmin': rmin,
    'mask': 1
}

rho = jnp.ones((nely, nelx))

loss_getter = setup_problem_solver_cvxopt(nelx, nely)

if __name__ == '__main__':
    t0 = time.time()
    # # Create a random problem
    # random_problem = problems.random_problem(width=nelx,
    #                                          height=nely,
    #                                          density=volfrac,
    #                                          mask_prob=0,
    #                                          debug_plot=False,
    #                                          r_scale=0.7,
    #                                          prob_factor=100)

    problem = mbb_beam(width=nelx, height=nely, density=volfrac)

    # Get the filters for the problem
    hoyer_filter = get_filters(filter_args)

    # Create a filter
    def apply_filters(rho):
        return hoyer_filter(rho)

    # loss_fn =  get_loss_fn(forces, normals)
    # c = loss_fn(rho)

    # loss_fn = to_solver.get_loss(problem.forces.flatten(),
    #                              problem.normals.flatten())
    forces = problem.forces.flatten()
    normals = problem.normals.flatten()

    loss_fn = loss_getter(problem.forces.flatten(),
                          problem.normals.flatten())

    loss_fn_jit = eqx.filter_jit(loss_fn)

    n_problems = 10

    def pipeline_fn(key):
        key, subkey = jax.random.split(key)
        rho = jax.random.uniform(subkey, shape=(nely, nelx), dtype=jnp.float64)
        loss = loss_fn_jit(rho)
        return loss

    key = jax.random.PRNGKey(0)
    def loop_timer(): return jax.block_until_ready(pipeline_fn(key))

    import optimistix as optx
    import optax

    # Perform an initial solve
    init_guess = volfrac * jnp.ones((nely, nelx))
    loss_0 = loss_fn_jit(init_guess)

    model = Siren(in_features=2,
                  hidden_features=128,
                  hidden_layers=3,
                  out_features=1,
                  outermost_linear=True,
                  omega_0=5.0)

    # Partition the model into a set of parameters, and static arguments
    params, static = eqx.partition(model, eqx.is_array)

    # Establish the coordinates for evaluation
    coords = jnp.meshgrid(jnp.linspace(0, 1, nelx), jnp.linspace(0, 1, nely))
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    def apply_model(model):
        rho = jax.vmap(model)(coords)
        rho = rho.reshape((nelx, nely))
        rho = hoyer_filter(rho)
        return rho

    # @jax.jit(backend="cpu")
    def compute_loss(params, args):
        static = args[0]
        model = eqx.combine(params, static)
        rho = apply_model(model)
        loss = loss_fn_jit(rho)
        return loss / loss_0

    compute_loss_jit = jax.jit(compute_loss, backend="cpu")

    optimizer = optx.OptaxMinimiser(optax.adam(1e-4),
                                    rtol=1e-5,
                                    atol=1e-5,
                                    verbose=frozenset({"step", "loss"}))
    t1 = time.time()
    best_params = optx.minimise(fn=compute_loss,
                                solver=optimizer,
                                y0=params,
                                args=(static, ),
                                max_steps=100,
                                throw=False)

    t2 = time.time()
    print("Total time:", t2 - t0)
    print("Optimisation time:", t2 - t1)
    print("Avg per iteration:", (t2 - t1) / 100)

    best_model = eqx.combine(best_params.value, static)

    # Best is the optimised model
    rho_best = apply_model(best_model)

    fig, ax = plt.subplots()
    cax = ax.imshow(rho_best, vmin=0.0, vmax=1.0)
    fig.colorbar(cax, ax=ax)

    print("Constraint violation:", hoyer_filter(rho_best).mean() - volfrac)

    plt.show()
