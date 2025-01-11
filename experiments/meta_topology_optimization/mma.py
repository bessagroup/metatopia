from os.path import join
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
import nlopt
import numpy as np
import pandas as pd
from common import (
    _threshold_design,
    get_design_parameterisation,
    get_meta_test_iterator,
)
from metatopia.filters import get_cone_filter
from metatopia.utils import get_grid_coords
from omegaconf import OmegaConf


jax.config.update("jax_enable_x64", True)

########################################################################
use_learned_init = True
########################################################################


@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg):
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)

    def create_optimization_functions(problem):
        def design_parameterisation(x):
            rho = x.reshape(domain_shape)
            rho = density_filter(rho, problem)
            return rho.reshape(domain_shape)

        @jax.jit
        def objective(x):
            rho = design_parameterisation(x)
            compliance = solver(rho, problem)
            return compliance

        @jax.jit
        def constraint(x):
            rho = design_parameterisation(x)
            return jnp.mean(rho) - problem["target_vf"].item()

        return design_parameterisation, objective, constraint

    def wrap_jax_func(func):
        def wrapper(x, grad):
            if grad.size > 0:
                value, _grad = jax.value_and_grad(func)(x)
                grad[:] = np.array(_grad)
            else:
                value = func(x)

            return np.array(value) * 1.0

        return wrapper

    iterator_fn = get_meta_test_iterator(cfg)
    iterator = iterator_fn(batch_size=1)

    # Create a dictionary to store the results
    # Determine suffix for keys based on use_learned_init
    suffix = "_learned_init" if use_learned_init else ""
    results = {
        "id": [],
        f"steps_mma{suffix}": [],
        f"compliance_mma{suffix}": [],
        f"loss_mma{suffix}": [],
        f"bw_loss_mma{suffix}": [],
        "target_vf": [],
    }

    solver = mtp.solver.setup_solver_cvxopt(**cfg.top_opt)

    mtp.logger.info("Running MMA on test problems")

    def get_initial_design(cfg, learned=False):
        if learned:
            # Set up the design model
            cfg_train = OmegaConf.load(
                join(cfg.load_checkpoint, ".hydra/config.yaml")
            )
            # Create a random key for use in the script
            key = jr.PRNGKey(cfg_train.seed)
            model_key, learner_key = jr.split(key)

            generic_model = mtp.models.get_model_by_name(
                cfg_train.base_model.name
            )(key=model_key, **cfg_train.base_model.hyperparameters)

            # Load the model parameters
            neural_design_parameterisation = get_design_parameterisation(
                cfg_train
            )
            learned_model = eqx.tree_deserialise_leaves(
                f"{cfg.load_checkpoint}/learned_model.eqx", generic_model
            )

            # Use the learned model to predict the initialisation
            coords = get_grid_coords(domain_shape)

            if cfg_train.strain_energy_input:
                e = problem["strain_energy"].reshape(-1, 1)
                input = jnp.concatenate([coords, e], axis=1)
            else:
                input = coords

            params, static = eqx.partition(learned_model, eqx.is_array)

            x0, _ = neural_design_parameterisation(
                input, problem, params, static, None
            )
            x0 = x0.squeeze().flatten()
        else:
            x0 = (
                np.ones(shape=(cfg.top_opt.Nx * cfg.top_opt.Ny,))
                * problem["target_vf"].item()
            )

        return x0.astype(np.float64)

    for i, problem in enumerate(iterator):

        # Get a random problem id between 30k and 31k
        if problem["id"] not in [30_925]:
            continue
        if (i + 1) % 10 == 0:
            mtp.logger.info(f"Solving problem {i + 1}/{len(iterator)}")

        design_parameterisation, objective, constraint = (
            create_optimization_functions(problem)
        )

        # Pick a single problem to remove the batch dimension
        problem = jax.tree.map(lambda x: x[0], problem)

        objective = wrap_jax_func(objective)
        constraint = wrap_jax_func(constraint)

        # Default initial guess
        x0 = get_initial_design(cfg, learned=use_learned_init)

        opt = nlopt.opt(nlopt.LD_MMA, x0.size)
        opt.set_lower_bounds(0.0)
        opt.set_upper_bounds(1.0)

        tol = cfg.convergence_tol
        opt.set_ftol_abs(tol)
        opt.set_ftol_rel(tol)

        opt.set_min_objective(objective)
        opt.add_inequality_constraint(constraint, 1e-8)
        max_iterations = cfg.meta_test_steps
        opt.set_maxeval(max_iterations + 1)

        # ###########################################################################
        # # Load a pre-trained model (optional)
        # ###########################################################################
        # Optimise the design
        x = opt.optimize(x0)

        # Thresholding
        rho = design_parameterisation(x)
        rho_t = _threshold_design(rho, problem["target_vf"].item())

        def design_compliance_and_loss(rho, problem):
            # Scale the compliance accordingly
            compliance = solver(rho, problem)
            loss = (
                compliance
                * (rho.mean() / problem["target_vf"])
                / problem["reference_compliance"]
            )
            return compliance, loss

        compliance, loss = design_compliance_and_loss(rho, problem)
        compliance_t, loss_t = design_compliance_and_loss(rho_t, problem)

        # Store the results
        results[f"steps_mma{suffix}"].append(opt.get_numevals() - 1)
        results[f"compliance_mma{suffix}"].append(compliance)
        results[f"loss_mma{suffix}"].append(loss)
        results[f"bw_loss_mma{suffix}"].append(loss_t)

        results["target_vf"].append(problem["target_vf"].item())
        results["id"].append(problem["id"].item())

    # Convert the results to a DataFrame
    df = pd.DataFrame(results)

    save_path = cfg.load_checkpoint

    # Save the results to csv
    results_path = Path(save_path) / cfg.dataset.name / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    base_name = f"mma{suffix}_test"

    df.to_csv(
        results_path / f"{base_name}_{cfg.meta_test_steps}.csv",
        index=False,
    )

    common_kwd = {"vmin": 0, "vmax": 1, "cmap": "Greys", "origin": "lower"}

    import matplotlib.pyplot as plt

    # Plot the initialization and final design side by side, use
    # subplots kwd to ensure square
    fig, ax = plt.subplots(
        1, 2, figsize=(10, 5), subplot_kw={"aspect": "equal"}
    )
    ax[0].imshow(x0.reshape(domain_shape), **common_kwd)
    ax[0].set_title("Initial design")
    ax[1].imshow(rho, **common_kwd)
    ax[1].set_title("Final design")

    plt.show()


if __name__ == "__main__":
    main()
