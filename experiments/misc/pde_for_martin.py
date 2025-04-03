# Standard
from functools import partial
from typing import Callable, Dict, List, Tuple

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import matplotlib.pyplot as plt
from jax import Array
from jaxtyping import PyTree


# Changes [Igor]
# - I changed the signature of the loss function to be more explicit and
#   used jax.Arrray for type annotations
# - I replaced the model with the built-in MLP model from Equinox
# - Changed the naming - initial conditions are now denoted with ic, boundary
#   conditions with bc
#                                                                 Data creation
# =============================================================================


def create_points(
    x_range: Tuple[float],
    t_range: Tuple[float],
    x_grid_resolution: int,
    t_grid_resolution: int,
    num_ic_points: int,
    num_bc_points: int,
    num_res_points: int,
    *,
    key: jr.PRNGKey,
) -> Dict[str, Array]:
    # Create residual points (randomly sampled)
    x_res_grid = jnp.linspace(x_range[0], x_range[1], x_grid_resolution)
    t_res_grid = jnp.linspace(t_range[0], t_range[1], t_grid_resolution)

    total_points = x_grid_resolution * t_grid_resolution
    indices_res = jr.choice(key, a=total_points, shape=(num_res_points,), replace=False)

    # Convert flat indices to 2D coordinates
    t_indices = indices_res // x_grid_resolution  # Row indices (time)
    x_indices = indices_res % x_grid_resolution  # Column indices (space)

    # Sample the points directly from the 1D linspaces
    x_res = x_res_grid[x_indices].reshape(-1, 1)
    t_res = t_res_grid[t_indices].reshape(-1, 1)

    # Create points for the initial condition (257 points, at t = 0)
    # u(x, 0) = sin(x)
    x_ic = jnp.linspace(x_range[0], x_range[1], num_ic_points).reshape(-1, 1)
    t_ic = jnp.zeros_like(x_ic)

    # Create points for the boundary conditions
    # Left boundary: x = 0, for 101 equally spaced points in time
    # u(0, t) = u(2π, t)

    t_bc = jnp.linspace(t_range[0], t_range[1], num_bc_points).reshape(-1, 1)
    x_bc_left = jnp.full_like(t_bc, 2 * jnp.pi)  # left boundary
    x_bc_right = jnp.zeros_like(t_bc)  # right boundary

    # Create the data dictionary
    return {
        "x_res": x_res,
        "t_res": t_res,
        "x_ic": x_ic,
        "t_ic": t_ic,
        "x_bc_left": x_bc_left,
        "x_bc_right": x_bc_right,
        "t_bc": t_bc,
    }


#                                                                Loss functions
# =============================================================================
def mse(x: Array, y: Array) -> Array:
    return jnp.mean((x - y) ** 2)


def convection_pde_loss(
    model: PyTree,
    x_res: Array,
    x_ic: Array,
    x_bc_left: Array,
    x_bc_right: Array,
    t_res: Array,
    t_ic: Array,
    t_bc: Array,
    loss_fn_res: Callable[[Array, Array], Array],
    loss_fn_bc: Callable[[Array, Array], Array],
    loss_fn_ic: Callable[[Array, Array], Array],
    beta: float,
) -> Array:
    # Vectorize the model
    def u(x, t):
        return eqx.filter_vmap(model)(jnp.concatenate([x, t], axis=-1))

    # Compute predictions
    u_ic = u(x_ic, t_ic)

    u_bc_left = u(x_bc_left, t_bc)
    u_bc_right = u(x_bc_right, t_bc)

    u_x = jax.grad(lambda x: jnp.sum(u(x, t_res)))(x_res)
    u_t = jax.grad(lambda t: jnp.sum(u(x_res, t)))(t_res)

    # PDE Residual Loss: u_t + beta * u_x = 0
    loss_res = loss_fn_res(u_t + beta * u_x, jnp.zeros_like(u_t))

    # BC loss: u(0, t) = u(2π, t)
    loss_bc = loss_fn_bc(u_bc_left - u_bc_right, jnp.zeros_like(u_bc_left))

    # IC loss: Enforcing u(x,0) = sin(x)
    loss_ic = loss_fn_ic(u_ic, jnp.sin(x_ic))

    # Combine losses
    total_loss = loss_res + loss_bc + loss_ic
    return total_loss


#                                                                 Example usage
# =============================================================================


def main():
    # Random key
    key = jr.key(1)  # PRNGKey is the legacy way of creating random keys!

    data_key, model_key = jr.split(key)  # This is important!

    # Define the convection coefficient
    beta = 40.0

    # Define the ranges and number of points
    x_range = (0.0, 2 * jnp.pi)  # Spatial domain
    t_range = (0.0, 1.0)  # Temporal domain

    x_grid_resolution = 255  # Number of points for plotting
    t_grid_resolution = 100  # Number of points for plotting

    # Number of points for initial/boundary conditions
    num_ic_points = 257
    num_bc_points = 101

    # Number of residual points
    num_res_points = 10_000

    data = create_points(
        x_range,
        t_range,
        x_grid_resolution,
        t_grid_resolution,
        num_ic_points,
        num_bc_points,
        num_res_points,
        key=data_key,
    )

    loss_fn = partial(
        convection_pde_loss, loss_fn_res=mse, loss_fn_bc=mse, loss_fn_ic=mse, beta=beta
    )

    model = eqx.nn.MLP(
        in_size=2,
        out_size=1,
        width_size=20,
        depth=3,
        activation=jax.nn.tanh,
        key=model_key,
    )

    #                                                                      Plotting
    # =============================================================================

    x_range = [0, 2 * jnp.pi]
    t_range = [0, 1]
    num_points_for_plotting = 100  # Number of points for plotting

    # Define the exact solution u(x, t) = sin(x - beta * t)

    def exact_solution(x, t, beta):
        return jnp.sin(x - beta * t)

    def model_solution(x, t):
        return eqx.filter_vmap(model)(jnp.concatenate([x, t], axis=-1))

    # Create the grid for x and t
    x_vals = jnp.linspace(x_range[0], x_range[1], num_points_for_plotting)
    t_vals = jnp.linspace(t_range[0], t_range[1], num_points_for_plotting)

    X, T = jnp.meshgrid(x_vals, t_vals)  # Create the meshgrid for x, t

    # Plot the results
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot the exact solution
    exact_sol = exact_solution(X, T, beta=beta)

    ax1 = axes[0]
    # Swap x and t in contourf
    c1 = ax1.contourf(T, X, exact_sol, 20, cmap="viridis")
    fig.colorbar(c1, ax=ax1)
    ax1.set_title("Exact Solution")
    ax1.set_xlabel("t")
    ax1.set_ylabel("x")

    # Calculate the minimum and maximum values for color scale consistency
    vmin = jnp.min(exact_sol)
    vmax = jnp.max(exact_sol)

    # Assuming the model is defined, we'll plot the MLP solution
    mlp_sol = model_solution(x=X.reshape(-1, 1), t=T.reshape(-1, 1)).reshape(
        num_points_for_plotting, num_points_for_plotting
    )

    # Plot the MLP solution
    ax2 = axes[1]
    # Swap x and t in contourf
    c2 = ax2.contourf(T, X, mlp_sol, 20, cmap="viridis", vmin=vmin, vmax=vmax)
    fig.colorbar(c2, ax=ax2)
    ax2.set_title(f"PINN solution, loss: {loss_fn(model, **data):.4e}")
    ax2.set_xlabel("t")
    ax2.set_ylabel("x")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
