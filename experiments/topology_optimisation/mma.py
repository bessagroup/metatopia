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
    get_meta_test_iterator,
)
from metatopia.filters import get_cone_filter, get_xu_volume_preserving_filter
from metatopia.utils import get_grid_coords
from omegaconf import OmegaConf


jax.config.update("jax_enable_x64", True)

########################################################################
use_meta_init = False
########################################################################


@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg):
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)
    xu_filter = get_xu_volume_preserving_filter()

    def create_optimization_functions(problem):
        beta = 1.0  # Reset beta

        def design_parameterisation(x):
            rho = x.reshape(domain_shape)
            rho = density_filter(rho, problem)
            rho = xu_filter(rho, beta)
            return rho.reshape(domain_shape)

        def objective(x):
            nonlocal beta
            rho = design_parameterisation(x)
            print(f"Beta: {beta}")
            beta *= 1.02
            compliance = solver(rho, problem)
            return compliance

        def constraint(x):
            return jnp.mean(x) - problem["target_vf"].item()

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
    # Determine suffix for keys based on use_meta_init
    suffix = "_meta" if use_meta_init else ""
    results = {
        "id": [],
        f"steps_mma{suffix}": [],
        f"compliance_mma{suffix}": [],
        f"loss_mma{suffix}": [],
        f"bw_loss_mma{suffix}": [],
        "target_vf": [],
    }

    solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

    mtp.logger.info("Running MMA on test problems")

    for i, problem in enumerate(iterator):
        if problem["id"] not in [30112, 30113]:
            continue
        else:
            mtp.logger.info(f"Processing {problem['id'].item()}")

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
        x0 = (
            np.ones(shape=(cfg.top_opt.Nx * cfg.top_opt.Ny,))
            * problem["target_vf"].item()
        )
        x0 = x0.astype(np.float64)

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

        import matplotlib.pyplot as plt

        plt.imshow(rho, vmin=0, vmax=1, cmap="Greys")
        plt.show()

        rho_t = _threshold_design(rho, problem["target_vf"].item())
        loss_t = solver(rho_t, problem) / problem["reference_compliance"]

        # Store the results
        results[f"steps_mma{suffix}"].append(opt.get_numevals() - 1)
        results[f"compliance_mma{suffix}"].append(opt.last_optimum_value())

        results[f"bw_loss_mma{suffix}"].append(loss_t)
        results[f"loss_mma{suffix}"].append(
            opt.last_optimum_value() / problem["reference_compliance"].item()
        )
        results["target_vf"].append(problem["target_vf"].item())
        results["id"].append(problem["id"].item())

    # Convert the results to a DataFrame
    df = pd.DataFrame(results)

    save_path = cfg.load_checkpoint

    # Save the results to csv
    results_path = Path(save_path) / cfg.dataset.name / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    base_name = f"mma{suffix}_test_repeats"

    df.to_csv(
        results_path / f"{base_name}_{cfg.meta_test_steps}.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
