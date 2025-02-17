"""Test Neural TO with different models.

Notes:
- Models are identified by their names in the config file. The models are
instantiated and used in the optimization loop.
- pixel model is run unconstrained, while the rest are run with the Hoyer
volume enforcing filter.
"""
import time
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
from hydra.utils import instantiate
from metatopia.filters import cone_filter, hoyer_volume_enforcing_filter
from omegaconf import DictConfig
import optax

# jax.config.update("jax_disable_jit", True)
jax.config.update("jax_enable_x64", True)

# Add model names here
CURRENT_MODELS_IN_CONFIG = ["cnn", "pixel", "fouer_mlp",
                            "siren", "latent_moduled_siren", "latent_siren",
                            "modulated_siren", "residual_siren"]


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    n_steps = 40
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvx_opt_ad_wrapped(cfg.top_opt,
                                                        with_jvp=True)
    model_name = cfg.model.name.lower()

    # Reparameterization models that do not require vmap
    if model_name in ["cnn", "pixel"]:
        model_factory = instantiate(cfg.model, _partial_=True)
        model = model_factory(design_shape=domain_shape)
        if model_name == "pixel":
            model = model.scale_init(cfg.problem.target_vf)
        use_vmap = False
    else:
        # For INR models
        use_vmap = True
        model = instantiate(cfg.model)

    # Data sample
    sample = instantiate(cfg.problem)
    volfrac = sample["target_vf"]

    def loss_fn(params, simp_penal):
        model = eqx.combine(params, static)
        if use_vmap:
            rho = jax.vmap(model)(coords)
            rho = rho.reshape(domain_shape)
        else:
            rho = model(None)
        if model_name != "pixel":
            rho = hoyer_volume_enforcing_filter(rho, target_vf=volfrac)
        else:
            # Apply sigmoid to the output of the pixel model
            rho = jax.nn.sigmoid(rho)
        rho = cone_filter(rho, domain_shape=domain_shape,
                          r_min=cfg.top_opt.filter_radius)
        rho = rho.reshape(domain_shape)
        compliance = solver(rho, sample, simp_penal) / \
            sample["reference_compliance"]
        loss = compliance
        return loss, {"rho": rho}

    def make_step(params, opt_state, simp_penal):
        (loss, rho), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            params, simp_penal)
        updates, opt_state = opt.update(grads, opt_state, params,
                                        value=loss, grad=grads,
                                        value_fn=lambda x: loss_fn(x, simp_penal)[0])
        params = eqx.apply_updates(params, updates)
        return params, opt_state, loss, rho

    def scan_fn(carry, _):
        params, opt_state, simp_penal = carry
        params, opt_state, loss, rho = make_step(params, opt_state, simp_penal)
        return (params, opt_state, simp_penal), (loss, rho)

    ####################################################################
    partial_filters = instantiate(cfg.filters)
    task_filter, _ = partial_filters(model=model)
    params, static = eqx.partition(model, task_filter)

    opt = instantiate(cfg.opt)
    opt_state = opt.init(params)
    simp_penal = cfg.top_opt.penalty

    sample['reference_compliance'] = solver(
        jnp.ones(domain_shape), sample, simp_penal)
    print(f"Running optimization for {n_steps} steps.")
    t0 = time.time()
    (params, opt_state, _), (losses, metrics) = eqxi.scan(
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
    mtp.logger.info(f"Final design vf = {jnp.mean(rhos[-1]):.3f}")
    mtp.logger.info("Done.")


if __name__ == "__main__":
    main()
