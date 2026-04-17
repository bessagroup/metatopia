"""
Resample degenerate samples in a dataset.

Scans a dataset for samples with NaN/Inf strain energy (caused by FEM solver
ArithmeticError fallback producing uniform element compliances), and regenerates
them in-place with fresh random problems.

Usage:
    python resample_degenerate.py --dataset test_cr_ood [--dry-run]
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import metatopia as mtp
import numpy as np
import numpy.random as npr
from omegaconf import OmegaConf
from utils import random_problem

jax.config.update("jax_enable_x64", True)


def process_strain_energy(ce):
    ce = np.log(ce)
    ce = 2.0 * (ce - np.min(ce)) / (np.max(ce) - np.min(ce)) - 1.0
    return ce


def is_valid(init_compliance, init_ce):
    """Check if a sample is valid (matches the fixed filter from generate_dataset.py)."""
    return (
        init_compliance > 0.0
        and not (init_ce <= 0.0).any()
        and not np.any(np.isnan(init_ce))
        and np.ptp(init_ce) > 0.0
    )


def find_degenerate_samples(data_path):
    """Scan dataset and return list of IDs with NaN/Inf strain energy."""
    bad_ids = []
    for f in sorted(data_path.glob("problem_*_strain_energy.npy")):
        se = np.load(f)
        if np.any(np.isnan(se)) or np.any(np.isinf(se)):
            sid = int(f.name.split("_")[1])
            bad_ids.append(sid)
    return bad_ids


def resample(data_path, cfg, bad_ids, seed_offset=999_999):
    """Regenerate the degenerate samples with fresh random problems."""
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

    # Use a different seed from the original generation to avoid reproducing
    # the same degenerate boundary conditions.
    npr.seed(cfg.seed + seed_offset)

    for sid in bad_ids:
        attempts = 0
        while True:
            attempts += 1
            random_vf = npr.uniform(low=cfg.vf_min, high=cfg.vf_max)
            problem = random_problem(
                Nx=cfg.Nx,
                Ny=cfg.Ny,
                target_vf=random_vf,
                p_edge=cfg.p_edge,
                distributed=cfg.distributed,
            )

            ref_design = jnp.ones(domain_shape) * problem["target_vf"]
            init_compliance, init_ce = solver(ref_design, problem)

            if is_valid(init_compliance, init_ce):
                problem["reference_compliance"] = init_compliance
                problem["strain_energy"] = process_strain_energy(init_ce)
                break

            if attempts % 10 == 0:
                mtp.logger.info(
                    f"  ID {sid}: {attempts} attempts so far..."
                )

        # Save the resampled data
        prefix = data_path / f"problem_{sid:06d}"
        for key in ("forces", "normals", "target_vf", "reference_compliance", "strain_energy"):
            np.save(f"{prefix}_{key}.npy", problem[key])
        np.save(f"{prefix}_id.npy", sid)

        mtp.logger.info(
            f"  Resampled ID {sid} (took {attempts} attempts, "
            f"target_vf={float(problem['target_vf']):.4f})"
        )


def main():
    parser = argparse.ArgumentParser(description="Resample degenerate dataset samples")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only scan and report, don't resample",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "to" / args.dataset
    cfg = OmegaConf.load(data_path / "conf.yaml")

    mtp.logger.info(f"Scanning {data_path} for degenerate samples...")
    bad_ids = find_degenerate_samples(data_path)

    if not bad_ids:
        mtp.logger.info("No degenerate samples found.")
        return

    mtp.logger.info(f"Found {len(bad_ids)} degenerate sample(s): {bad_ids}")

    if args.dry_run:
        return

    mtp.logger.info("Resampling...")
    resample(data_path, cfg, bad_ids)

    # Write manifest so downstream scripts know which IDs were resampled.
    manifest = data_path / "resampled_ids.json"
    manifest.write_text(json.dumps(bad_ids))
    mtp.logger.info(f"Wrote manifest to {manifest}")

    mtp.logger.info("Done. Verifying...")

    # Verify
    remaining = find_degenerate_samples(data_path)
    if remaining:
        mtp.logger.error(f"Verification failed! Still degenerate: {remaining}")
    else:
        mtp.logger.info("All samples verified clean.")


if __name__ == "__main__":
    main()
