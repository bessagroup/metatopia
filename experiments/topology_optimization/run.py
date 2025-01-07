import time
from os.path import join

import equinox as eqx
import equinox.internal as eqxi
import hydra
import jax
import jax.numpy as jnp
import jax.tree as jt
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import metatopia as mtp
import metatopia.utils as mtpu
import numpy as np
import optax
from hydra.utils import instantiate
from metatopia.filters import get_cone_filter, get_hoyer_filter
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

    # Reparameterization model
    model = instantiate(cfg.model)

    # Data sample
    sample = instantiate(cfg.problem)

    reference_rho = np.ones(domain_shape) * sample["target_vf"]
    reference_compliance = solver(reference_rho, sample)

    sample = eqx.tree_at(lambda x: x["reference_compliance"], sample,
                         reference_compliance)

    density_filter = get_cone_filter(domain_shape,
                                     filter_radius=cfg.top_opt.filter_radius)
    hoyer_filter = get_hoyer_filter()

    def design_parameterisation(input, sample, params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho, sample)  # Volume preserving
        rho = hoyer_filter(rho, sample)  # Enforce volume

        return rho.reshape(domain_shape)

    def loss_fn(params):
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample) / sample["reference_compliance"]
        loss = compliance
        return loss, {"rho": rho}

    def make_step(params, opt_state):
        (loss,
         metrics), grads = eqx.filter_value_and_grad(loss_fn,
                                                     has_aux=True)(params)

        updates, opt_state = opt.update(grads, opt_state, params)
        params = eqx.apply_updates(params, updates)

        return params, opt_state, loss, metrics

    def scan_fn(carry, _):
        params, opt_state = carry
        params, opt_state, loss, metrics = make_step(params, opt_state)
        return (params, opt_state), (loss, metrics)

    ####################################################################
    partial_filters = instantiate(cfg.filters)
    task_filter, _ = partial_filters(model=model)
    params, static = eqx.partition(model, task_filter)

    # mtp.logger.info(params)
    opt = instantiate(cfg.opt)
    opt_state = opt.init(params)

    n_steps = cfg.n_steps
    mtp.logger.info(f"Running optimization for {n_steps} steps.")
    t0 = time.time()

    (params, opt_state), (losses, metrics) = eqxi.scan(
        scan_fn,
        (params, opt_state),
        None,
        length=n_steps + 1,  # For the final loss
        kind="lax",
    )
    rhos = metrics["rho"]
    t1 = time.time()

    mtp.logger.info(f"Optimization finished in {t1-t0:.3f} seconds.\n"
                    f"Final loss: {losses[-1]:.3f}.\n"
                    "Creating animation.")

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
    (line, ) = ax2.plot([], [], "b-", linewidth=2.0)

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
        ydata = losses[:i + 1]
        line.set_data(xdata, ydata)
        ax2.set_title(f"Compliance: {losses[i]:.4f}")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Compliance")
        ax2.grid(True)

        return [im, line]

    anim = animation.FuncAnimation(fig,
                                   animate,
                                   frames=n_steps + 1,
                                   interval=50,
                                   blit=True)

    # [TODO] Make this more robust (relative paths)
    # Get current file path
    save_name = "optimization_trajectory.gif"
    save_path = "experiments/topology_optimization/animations"

    anim.save(join(save_path, save_name), writer="pillow")
    plt.close()

    # Save the final topology as well

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(
        rhos[-1],
        **plot_settings,
    )
    ax.set_title("Final design")
    plt.savefig(join(save_path, "final_design.png"))

    mtp.logger.info("Done.")


if __name__ == "__main__":
    main()
