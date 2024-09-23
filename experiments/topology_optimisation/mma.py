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
    threshold_design,
)
from metatopia.filters import get_cone_filter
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

    mtp.logger.info("Running MMA on test problems")

    missing_problems = [
        259,
        899,
        134,
        518,
        265,
        907,
        908,
        911,
        402,
        148,
        22,
        534,
        918,
        281,
        794,
        411,
        159,
        931,
        805,
        38,
        295,
        40,
        41,
        423,
        683,
        808,
        940,
        175,
        687,
        434,
        307,
        692,
        949,
        950,
        823,
        186,
        60,
        317,
        577,
        194,
        198,
        327,
        582,
        74,
        458,
        587,
        208,
        340,
        343,
        855,
        474,
        220,
        867,
        996,
        229,
        613,
        616,
        744,
        875,
        492,
        493,
        240,
        754,
        627,
        373,
        629,
        375,
        121,
        251,
        767,
    ]

    for i, problem in enumerate(iterator):
        if problem["id"].item() not in missing_problems:
            continue
        else:
            mtp.logger.info(f"Processing {problem['id'].item()}")

        if (i + 1) % 10 == 0:
            mtp.logger.info(f"Solving problem {i + 1}/{len(iterator)}")
        # Set up the solver
        solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

        def design_parameterisation(x):
            rho = x.reshape(domain_shape)
            rho = density_filter(rho, problem)
            return rho.reshape(domain_shape)

        @jax.jit
        def _objective(x):
            rho = design_parameterisation(x)
            # Solve FE for compliance
            compliance = solver(rho, problem)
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
