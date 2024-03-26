import jax.numpy as jnp
import jax
import optimistix as optx
import optax
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import time
import jax.random as jr
import equinox as eqx

import hydra
from omegaconf import DictConfig

jax.config.update("jax_enable_x64", True)


@jax.jit
def rastrigin(x, args):
    A = 10.0
    res = A * x.shape[0] + jnp.sum(x**2 - A * jnp.cos(2 * jnp.pi * x), axis=0)
    return res, res


# How can we extract the losses for a single_step_solve?


def single_step_solve(solver, y0, max_steps):
    sol = optx.minimise(rastrigin,
                        solver,
                        max_steps=max_steps,
                        y0=y0,
                        has_aux=True,
                        throw=False)
    # Return both value and aux - same thing in our case!
    return sol.value, sol.aux


def multi_step_solve(solver, y0, max_steps):
    def body_fn(carry, xs):
        old_sol = carry
        out = step_fn(y0=old_sol)
        new_sol = out.value
        loss = out.aux
        # Return (carry, y)
        return new_sol, loss

    step_fn = eqx.Partial(optx.minimise,
                          rastrigin,
                          solver,
                          max_steps=1,
                          has_aux=True,
                          throw=False)

    # We are not interested in the intermediate solutions, only the final one
    sol, losses = jax.lax.scan(body_fn, y0, None, length=max_steps)
    
    return sol, losses


def get_y0_batch(key, n_start_pts):
    return jr.uniform(key, (n_start_pts, 2), minval=-5.12, maxval=5.12)


@eqx.filter_jit
def batch_multi_step_solve(solver, y0s, max_steps):
    sols, losses = jax.vmap(multi_step_solve, in_axes=(None, 0, None))(solver, y0s,
                                                               max_steps)
    return sols, losses


@eqx.filter_jit
def batch_single_step_solve(solver, y0s, max_steps):
    sols, losses = jax.vmap(single_step_solve,
                            in_axes=(None, 0, None))(solver, y0s, max_steps)
    return sols, losses


def plot_rastrigin(points, init_points):
    # Ensure points and init_points are 2D arrays
    points = jnp.atleast_2d(points)
    init_points = jnp.atleast_2d(init_points)

    # Generate a grid of points within the domain
    x = jnp.linspace(-5.12, 5.12, 100)
    y = jnp.linspace(-5.12, 5.12, 100)

    X, Y = jnp.meshgrid(x, y)
    Z, _ = rastrigin(jnp.array([X, Y]), None)

    true_min = jnp.array([0.0, 0.0]).reshape(-1, )

    # Plot the function
    fig, ax = plt.subplots(figsize=(10, 10))
    contour_set = ax.contourf(X, Y, Z, 50, cmap='viridis')

    # Create an axis on the right for the colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)

    # Add the colorbar to match the height of the contour plot
    plt.colorbar(contour_set, cax=cax)

    UV = (points - init_points)

    ax.quiver(init_points[:, 0],
              init_points[:, 1],
              UV[:, 0],
              UV[:, 1],
              angles='xy',
              scale_units='xy',
              scale=1,
              color='k',
              width=0.005)

    ax.scatter(init_points[:, 0],
               init_points[:, 1],
               c='orange',
               edgecolors='k',
               label='Initial guesses')
    ax.scatter(points[:, 0],
               points[:, 1],
               c='r',
               edgecolors='k',
               label='Optimised points')

    ax.scatter(true_min[0],
               true_min[1],
               c='w',
               edgecolors='k',
               marker='*',
               s=200,
               label='True minimum')
    ax.set_title('Contour Plot of Rastrigin Function')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    ax.legend()
    plt.show()

def plot_losses(losses):
    # Given a batch of losses, plots their progression with number of
    # stepss
    fig, ax = plt.subplots(figsize=(8, 5))

    for idx, loss in enumerate(losses):
        plt.plot(loss, label=f"Sample {idx + 1}", linewidth=1.6)
    
    plt.ylabel('Loss value')
    plt.ylabel('Iteration')
    
    plt.legend(ncol=2)
    plt.show()
    plt.title("Evolution of loss from different starting points")

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    solver = optx.OptaxMinimiser(
        optax.adam(cfg.learning_rate),
        rtol=1e-8,
        atol=1e-8,
    )

    # The key used for generating random starting points
    key = jr.PRNGKey(cfg.seed)
    # The maximum number of steps for each point
    max_steps = cfg.max_steps
    # Number of starting points
    n_start_pts = cfg.n_start_pts
    n_trials = cfg.n_trials
    # Whether to use single-step or multi-step solve
    is_single_step = cfg.is_single_step
    print(f"Running on {jax.default_backend().upper()}")
    solver_name = 'single-step' if is_single_step else 'multi-step'

    print(f"Starting the {solver_name} solver with {n_start_pts} "
          f"starting point(s) for {n_trials} trial(s).")

    # Generate random starting points
    y0s = get_y0_batch(key, n_start_pts)

    start = time.time()

    solve_fn = batch_single_step_solve if is_single_step else batch_multi_step_solve

    # Running multiple trials for benchmarking
    for _ in range(n_trials):
        sols, losses = solve_fn(solver, y0s, max_steps)

    # Wait for all computations to finish
    losses.block_until_ready()
    sols.block_until_ready()

    end = time.time()

    print(f"Done. Solve took {(end - start)/n_trials:.3f} seconds per trial")

    plot_rastrigin(sols, y0s)

    # It only makes sense to plot the losses when 
    # we collect them for all iters
    
    if not is_single_step:
        plot_losses(losses)


if __name__ == "__main__":
    main()
