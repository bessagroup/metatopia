from os.path import join
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib as mpl
import matplotlib.pyplot as plt
import metatopia as mtp
import nlopt
import numpy as np
import pandas as pd
from common import get_design_parameterisation
from metatopia.dataset import get_iterator_fn
from metatopia.filters import get_cone_filter
from metatopia.utils import get_grid_coords
from omegaconf import DictConfig, OmegaConf


jax.config.update("jax_enable_x64", True)


MM = 0.0393701  # millimeter in inches (1 mm = 0.0393701 in)

FIGWIDTH_2 = 183 * MM
FIGWIDTH_1 = 89 * MM

SMALL_FIGURE = (FIGWIDTH_1, FIGWIDTH_1)


def plot_test_design(design, problem):
    fig, ax = plt.subplots(1, 1, figsize=SMALL_FIGURE)

    design = design.squeeze()

    Ny, Nx = design.shape
    x = np.arange(Nx + 1)
    y = np.arange(Ny + 1)

    cmap = mpl.colormaps.get_cmap("Dark2")
    colors = cmap.colors
    im = ax.pcolormesh(
        x,
        y,
        design,
        antialiased=True,
        vmin=0,
        vmax=1,
        zorder=0,
        cmap="Greys",
        edgecolors="None",
    )

    # Add forces using quiver
    force = problem["forces"][0]
    force_indices = np.argwhere(np.any(force != 0, axis=2))

    Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
    Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

    base_Nx, base_Ny = 64, 64

    ax.scatter(
        force_indices[:, 0],
        force_indices[:, 1],
        linewidths=0,
        color=colors[1],
        label="Forces",
        zorder=2,
        clip_on=False,
    )

    # [NOTE] The scaling solution here is bit hacky
    ax.quiver(
        force_indices[:, 0],
        force_indices[:, 1],
        Fx,
        Fy,
        angles="xy",
        scale_units="xy",
        scale=0.2 * (base_Nx / Nx),
        color=colors[1],
        linewidths=0,
        width=0.010,
        zorder=2,
        clip_on=False,
    )

    # Add supports as scatter points
    support = problem["normals"][0]
    x_support_indices = np.argwhere((support[:, :, 0] != 0))
    y_support_indices = np.argwhere((support[:, :, 1] != 0))

    ax.scatter(
        x_support_indices[:, 0],
        x_support_indices[:, 1],
        marker=6,
        s=30,
        linewidths=0,
        color=colors[0],
        label="X supports",
        zorder=2,
        clip_on=False,
    )

    ax.scatter(
        y_support_indices[:, 0],
        y_support_indices[:, 1],
        linewidths=0,
        marker=5,
        s=30,
        color=colors[3],
        label="Y supports",
        zorder=2,
        clip_on=False,
    )

    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.set_xticks([])

    ax.set_axisbelow(True)

    for k, spine in ax.spines.items():
        spine.set_zorder(0)

    plt.show()


@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg):
    data_path = "experiments/topology_optimisation/data/default/test"

    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)

    iterator_fn = get_iterator_fn(data_path, seed=0)
    iterator = iterator_fn(batch_size=1)

    # Create a dictionary to store the results
    results = {
        "steps_mma": [],
        "compliance_mma": [],
        "loss_mma": [],
        "target_vf": [],
    }

    for i, problem in enumerate(iterator):
        # Set up the solver
        solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

        def design_parameterisation(x):
            rho = x.reshape(domain_shape)
            rho = density_filter(rho, problem)
            return rho.reshape(domain_shape)

        # Initial guess
        x0 = (
            np.ones(shape=(cfg.top_opt.Nx * cfg.top_opt.Ny,))
            * problem["target_vf"].item()
        )
        x0 = x0.astype(np.float64)

        # design_parameterisation = get_design_parameterisation(cfg)
        @jax.jit
        def _objective(x):
            rho = design_parameterisation(x)
            # Solve FE for compliance
            compliance = solver(rho, problem)
            # jax.debug.print("compliance: {x}", x=compliance)
            # loss = compliance / problem["reference_compliance"].item()
            return compliance

        @jax.jit
        def _constraint(x):
            constraint = jnp.mean(x) - problem["target_vf"].item()
            return constraint

        def wrap_jax_func(func):
            def wrapper(x, grad):
                if grad.size > 0:
                    value, _grad = jax.value_and_grad(func)(x)
                    grad[:] = np.array(_grad)
                else:
                    value = func(x)

                return np.array(value) * 1.0

            return wrapper

        objective = wrap_jax_func(_objective)
        constraint = wrap_jax_func(_constraint)

        # Optimisation setup
        opt = nlopt.opt(nlopt.LD_MMA, x0.size)
        opt.set_lower_bounds(0.0)
        opt.set_upper_bounds(1.0)

        opt.set_ftol_abs(1e-5)
        opt.set_ftol_rel(1e-5)

        opt.set_min_objective(objective)
        opt.add_inequality_constraint(constraint, 1e-8)
        max_iterations = 200
        opt.set_maxeval(max_iterations + 1)

        # ###########################################################################
        # # Load a pre-trained model (optional)
        # ###########################################################################
        # # Set up the design model
        # cfg_train = OmegaConf.load(join(cfg.load_checkpoint, ".hydra/config.yaml"))
        # # Create a random key for use in the script
        # key = jr.PRNGKey(cfg_train.seed)
        # model_key, learner_key = jr.split(key)

        # generic_model = mtp.models.get_model_by_name(cfg_train.base_model.name)(
        #     key=model_key, **cfg_train.base_model.hyperparameters
        # )

        # # Load the model parameters
        # design_function = get_design_parameterisation(cfg_train)

        # import equinox as eqx

        # learned_model = eqx.tree_deserialise_leaves(
        #     f"{cfg.load_checkpoint}/learned_model.eqx", generic_model
        # )

        # # Use the learned model to predict the initialisation
        # coords = get_grid_coords(domain_shape)

        # if cfg_train.strain_energy_input:
        #     e = problem["strain_energy"].reshape(-1, 1)
        #     input = jnp.concatenate([coords, e], axis=1)
        # else:
        #     input = coords

        # params, static = eqx.partition(learned_model, eqx.is_array)

        # x0 = jax.vmap(design_function, in_axes=(None, 0, None, None))(input, problem, params, static)

        # x0 = x0.squeeze().flatten()

        # Optimise the design
        x = opt.optimize(x0)

        # Store the results
        results["steps_mma"].append(opt.get_numevals() - 1)
        results["compliance_mma"].append(opt.last_optimum_value())
        results["loss_mma"].append(
            opt.last_optimum_value() / problem["reference_compliance"].item()
        )
        results["target_vf"].append(problem["target_vf"].item())

    # Convert the results to a DataFrame
    df = pd.DataFrame(results)

    save_path = cfg.load_checkpoint

    # Save the results to csv
    results_path = Path(save_path) / cfg.dataset.name / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        results_path / f"mma_test_{cfg.meta_test_steps}.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
