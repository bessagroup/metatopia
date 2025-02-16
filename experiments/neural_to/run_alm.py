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
from hydra.utils import instantiate
from metatopia.filters import cone_filter, hoyer_volume_enforcing_filter
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


def discreteness_constraint(rho):
    """Measure of non-discreteness: ∑(4ρ(1-ρ))
    Returns 0 for perfectly discrete (0/1) solution, positive otherwise"""
    return jnp.mean(4 * rho * (1 - rho))


def update_penalties(mu, lambda_val, nu, constraint, alpha=0.9, gamma=0.01, eps=1e-8):
    """Update penalty parameters for constraint"""
    nu = nu * alpha + (1 - alpha) * constraint**2
    mu = gamma / (jnp.sqrt(jnp.abs(nu)) + eps)
    lambda_val = lambda_val + mu * constraint
    return mu, lambda_val, nu


@hydra.main(version_base=None, config_path="conf", config_name="conf_alm")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_wrinkle_cvxopt(**cfg.top_opt)

    # Reparameterization model
    model = instantiate(cfg.model)

    # Data sample
    sample = instantiate(cfg.problem)

    reference_rho = jnp.ones(domain_shape) * sample["target_vf"]
    reference_compliance, wrinkle = solver(reference_rho, sample)

    print(reference_compliance)
    print(wrinkle.shape)

    # sample = eqx.tree_at(
    #     lambda x: x["reference_compliance"], sample, reference_compliance
    # )

    # density_filter = partial(
    #     cone_filter, domain_shape=domain_shape, r_min=cfg.top_opt.filter_radius
    # )

    # hoyer_filter = partial(hoyer_volume_enforcing_filter, target_vf=sample["target_vf"])

    # def design_parameterisation(input, sample, params, static):
    #     model = eqx.combine(params, static)
    #     rho = jax.vmap(model)(input)
    #     rho *= 10.0  # Boost the signal prior to filtering
    #     rho = density_filter(rho)  # Maintain minimum feature size
    #     rho = hoyer_filter(rho)  # Enforce volume fraction
    #     return rho.reshape(domain_shape)

    # def loss_fn(params, lambda_disc, mu_disc):
    #     rho = design_parameterisation(coords, sample, params, static)
    #     compliance, _, _, _ = solver(rho, sample)
    #     normalized_compliance = compliance / sample["reference_compliance"]

    #     # Discreteness constraint
    #     disc_constraint = discreteness_constraint(rho)

    #     # Augmented Lagrangian terms for discreteness
    #     loss = (
    #         normalized_compliance
    #         + lambda_disc * disc_constraint
    #         + mu_disc * disc_constraint**2
    #     )

    #     return loss, {
    #         "rho": rho,
    #         "disc_constraint": disc_constraint,
    #         "volume": jnp.mean(rho),
    #         "compliance": compliance,
    #     }

    # def make_step(params, opt_state, lambda_disc, mu_disc, nu_disc):
    #     (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
    #         params, lambda_disc, mu_disc
    #     )

    #     updates, opt_state = opt.update(grads, opt_state, params)
    #     params = eqx.apply_updates(params, updates)

    #     # Update ALM parameters for discreteness
    #     mu_disc, lambda_disc, nu_disc = update_penalties(
    #         mu_disc, lambda_disc, nu_disc, metrics["disc_constraint"]
    #     )

    #     return params, opt_state, loss, metrics, lambda_disc, mu_disc, nu_disc

    # def scan_fn(carry, _):
    #     params, opt_state, lambda_disc, mu_disc, nu_disc = carry
    #     params, opt_state, loss, metrics, lambda_disc, mu_disc, nu_disc = make_step(
    #         params, opt_state, lambda_disc, mu_disc, nu_disc
    #     )
    #     return (params, opt_state, lambda_disc, mu_disc, nu_disc), (loss, metrics)

    # ####################################################################
    # partial_filters = instantiate(cfg.filters)
    # task_filter, _ = partial_filters(model=model)
    # params, static = eqx.partition(model, task_filter)

    # # Initialize optimizer and ALM parameters
    # opt = instantiate(cfg.opt)
    # opt_state = opt.init(params)
    # # Discreteness parameters
    # lambda_disc = jnp.array(0.0)
    # mu_disc = jnp.array(1.0)
    # nu_disc = jnp.array(0.0)

    # n_steps = cfg.n_steps
    # mtp.logger.info(f"Running optimization for {n_steps} steps.")
    # t0 = time.time()

    # (params, opt_state, lambda_disc, mu_disc, nu_disc), (losses, metrics) = eqxi.scan(
    #     scan_fn,
    #     (params, opt_state, lambda_disc, mu_disc, nu_disc),
    #     None,
    #     length=n_steps + 1,
    #     kind="lax",
    # )

    # rhos = metrics["rho"]
    # disc_constraints = metrics["disc_constraint"]
    # volumes = metrics["volume"]
    # compliances = metrics["compliance"]
    # t1 = time.time()

    # mtp.logger.info(
    #     f"Optimization finished in {t1-t0:.3f} seconds. "
    #     f"Final compliance: {compliances[-1]:.3f}. "
    #     f"Final volume: {volumes[-1]:.3f}, "
    #     f"Final discreteness: {disc_constraints[-1]:.3f}. "
    #     "Creating animation."
    # )

    # ###################################################################
    # # Create animation
    # fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    # plot_settings = {
    #     "vmin": 0.0,
    #     "vmax": 1.0,
    #     "cmap": "Grays",
    # }

    # # Set static axes for plots
    # ax2.set_xlim(0, n_steps)
    # ax2.set_ylim(jnp.min(compliances), jnp.max(compliances))
    # ax3.set_xlim(0, n_steps)
    # ax3.set_ylim(0.0, jnp.max(disc_constraints))

    # (line1,) = ax2.plot([], [], "b-", linewidth=2.0)
    # (line2,) = ax3.plot([], [], "r-", linewidth=2.0)

    # def animate(i):
    #     # Structure plot
    #     ax1.clear()
    #     im = ax1.imshow(rhos[i], **plot_settings)
    #     ax1.set_title(f"Design at iteration {i}")

    #     # Update loss plot
    #     xdata = range(i + 1)
    #     line1.set_data(xdata, compliances[: i + 1])
    #     ax2.set_title(f"Compliance: {compliances[i]:.4f}")
    #     ax2.set_xlabel("Iteration")
    #     ax2.set_ylabel("Compliance")
    #     ax2.grid(True)

    #     # Update discreteness plot
    #     line2.set_data(xdata, disc_constraints[: i + 1])
    #     ax3.set_title(f"Discreteness: {disc_constraints[i]:.4f}")
    #     ax3.set_xlabel("Iteration")
    #     ax3.set_ylabel("Discreteness Measure")
    #     ax3.grid(True)

    #     return [im, line1, line2]

    # anim = animation.FuncAnimation(
    #     fig, animate, frames=n_steps + 1, interval=50, blit=True
    # )

    # file_path = Path(__file__).parent.resolve()
    # save_path = file_path / "animations"
    # save_path.mkdir(parents=True, exist_ok=True)
    # save_name = "optimization_trajectory.gif"

    # anim.save(save_path / save_name, writer="pillow")
    # plt.close()

    # # Save the final topology
    # fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    # ax.imshow(rhos[-1], **plot_settings)
    # ax.set_title("Final design")
    # plt.savefig(save_path / "final_design.png")

    # mtp.logger.info("Done.")


if __name__ == "__main__":
    main()
