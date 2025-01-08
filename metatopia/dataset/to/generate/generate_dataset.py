import os
import time
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import metatopia as mtp
import numpy as np
import numpy.random as npr
from omegaconf import DictConfig
from utils import random_problem


jax.config.update("jax_enable_x64", True)


def process_strain_energy(ce):
    ce = np.log(ce)
    ce = 2.0 * (ce - np.min(ce)) / (np.max(ce) - np.min(ce)) - 1.0
    return ce


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig):
    current_file = Path(__file__).resolve()
    project_root = current_file.parents[4]
    data_path = project_root / "data" / cfg.name
    data_path.mkdir(parents=True, exist_ok=True)

    solver = mtp.solver.setup_solver_cvxopt_elementwise(
        young=cfg.young,
        young_min=cfg.young_min,
        poisson=cfg.poisson,
        Lx=cfg.Lx,
        Ly=cfg.Ly,
        Nx=cfg.Nx,
        Ny=cfg.Ny,
        penalty=cfg.penalty,
    )

    domain_shape = (cfg.Ny, cfg.Nx)

    mtp.logger.info(f"Generating dataset with {cfg.n_problems} tasks.")

    # Set a random seed for reproducibility
    npr.seed(cfg.seed)

    j = 0
    skipped_problems = 0

    t0 = time.time()

    while j < cfg.n_problems:
        random_vf = npr.uniform(low=cfg.vf_min, high=cfg.vf_max)

        problem = random_problem(
            Nx=cfg.Nx,
            Ny=cfg.Ny,
            target_vf=random_vf,
            p_edge=cfg.p_edge,
        )

        ref_design = jnp.ones(domain_shape) * problem["target_vf"]
        init_compliance, init_ce = solver(ref_design, problem)

        if init_compliance > 0.0 and not (init_ce <= 0.0).any():
            problem["reference_compliance"] = init_compliance
            problem["strain_energy"] = process_strain_energy(init_ce)
            data = problem

            np.savez(f"{data_path}/problem_{j:06d}.npz", **data)
            j += 1

            if j % 100 == 0:
                mtp.logger.info(f"Generated {j} problems.")
        else:
            mtp.logger.warning("Skipping problem.")
            skipped_problems += 1

    mtp.logger.info(
        f"Dataset generation completed. Dataset saved to {data_path}"
    )

    t1 = time.time()

    mtp.logger.info(f"Time per problem: {(t1 - t0)/cfg.n_problems:.2f} s")
    mtp.logger.info(f"Skipped {skipped_problems} problems.")


if __name__ == "__main__":
    main()
