import time
from functools import partial
from pathlib import Path

import equinox as eqx
import equinox.internal as eqxi
import hydra
import jax
import jax.numpy as jnp
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import metatopia as mtp
import metatopia.utils as mtpu
import numpy as np
from hydra.utils import instantiate
from metatopia.filters import cone_filter, hoyer_volume_enforcing_filter
from omegaconf import DictConfig

jax.config.update("jax_disable_jit", True)
jax.config.update("jax_enable_x64", True)


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt_test(cfg.top_opt)

    # Reparameterization model
    model = instantiate(cfg.model)

    # Data sample
    sample = instantiate(cfg.problem)

    def loss_fn(params, simp_penal):
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample, simp_penal) / \
            sample["reference_compliance"]
        loss = compliance
        return loss, {"rho": rho}

    def make_step(params, opt_state, simp_penal):
        (loss, rho), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            params, simp_penal
        )
        updates, opt_state = opt.update(grads, opt_state, params)
        params = eqx.apply_updates(params, updates)

        return params, opt_state, loss, metrics

    def scan_fn(carry, _):
        params, opt_state, simp_penal = carry
        params, opt_state, loss, rho = make_step(params, opt_state, simp_penal)
        return (params, opt_state, simp_penal), (loss, rho)

    ####################################################################
    partial_filters = instantiate(cfg.filters)
    task_filter, _ = partial_filters(model=model)
    params, static = eqx.partition(model, task_filter)

    opt = optax.adam(1e-4)
    opt_state = opt.init(params)

    simp_penal = cfg.top_opt.penalty
    n_steps = 100
    print(f"Running optimization for {n_steps} steps.")
    t0 = time.time()

    (params, opt_state), (losses, metrics) = eqxi.scan(
        scan_fn,
        (params, opt_state, simp_penal),
        None,
        length=n_steps + 1,  # For the final loss
        kind="lax",
    )
    rhos = metrics["rho"]
    t1 = time.time()

    mtp.logger.info(
        f"Optimization finished in {t1-t0:.3f} seconds. "
        f"Final loss: {losses[-1]:.3f}. "
        "Creating animation."
    )

    ###################################################################
    # Create animation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_settings = {
        "vmin": 0.0,
        "vmax": 1.0,
        "cmap": "Grays",
    }

    # Set static axes for loss plot
    ax2.set_xlim(0, n_steps)
    ax2.set_ylim(jnp.min(losses), jnp.max(losses))
    (line,) = ax2.plot([], [], "b-", linewidth=2.0)

    def animate(i):
        # Structure plot
        ax1.clear()
        im = ax1.imshow(
            rhos[i].reshape(domain_shape),
            **plot_settings,
        )

        ax1.set_title(f"Design at iteration {i}")

        # Update loss plot
        xdata = range(i + 1)
        ydata = losses[: i + 1]
        line.set_data(xdata, ydata)
        ax2.set_title(f"Compliance: {losses[i]:.4f}")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Compliance")
        ax2.grid(True)

        return [im, line]

    anim = animation.FuncAnimation(
        fig, animate, frames=n_steps + 1, interval=50, blit=True
    )

    # [TODO] Make this more robust (relative paths)
    # Get current file path

    file_path = Path(__file__).parent.resolve()
    save_path = file_path / "animations"
    save_path.mkdir(parents=True, exist_ok=True)
    save_name = "optimization_trajectory.gif"

    anim.save(save_path / save_name, writer="pillow")
    plt.close()

    # Save the final topology as well

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(
        rhos[-1],
        **plot_settings,
    )
    ax.set_title("Final design")
    plt.savefig(save_path / "final_design.png")

    mtp.logger.info("Done.")


if __name__ == "__main__":
    main()
