"""
Debug script to investigate Hoyer filter failures on specific samples.

Loads a specific sample by ID from a dataset, runs the design parameterisation
pipeline step by step, and prints diagnostics about the design values at each
stage to understand why the bisection root-finding fails.

Usage:
    python debug_hoyer.py [--ids 453 810] [--dataset test_cr_ood]
"""

import argparse
import sys
from functools import partial
from os.path import join
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from metatopia.filters import cone_filter
from metatopia.utils import get_grid_coords

from common import get_design_parameterisation, get_loss_fn, load_learned_model

jax.config.update("jax_enable_x64", True)


def load_sample(data_dir: Path, sample_id: int) -> dict:
    """Load a single sample directly from .npy files (bypasses DALI)."""
    prefix = data_dir / f"problem_{sample_id:06d}"
    sample = {
        "forces": jnp.array(np.load(f"{prefix}_forces.npy")),
        "normals": jnp.array(np.load(f"{prefix}_normals.npy")),
        "target_vf": jnp.array(np.load(f"{prefix}_target_vf.npy")).squeeze(),
        "reference_compliance": jnp.array(
            np.load(f"{prefix}_reference_compliance.npy")
        ).squeeze(),
        "strain_energy": jnp.array(np.load(f"{prefix}_strain_energy.npy")),
        "id": jnp.array(np.load(f"{prefix}_id.npy")).squeeze(),
    }
    return sample


def debug_hoyer_filter(design: jax.Array, target_vf: float, label: str = ""):
    """Run the Hoyer filter with detailed diagnostics."""
    print(f"\n{'=' * 60}")
    print(f"Hoyer filter diagnostics {label}")
    print(f"{'=' * 60}")

    def logit(p):
        p = jnp.clip(p, 0, 1)
        return jnp.log(p) - jnp.log(1.0 - p)

    print(f"  target_vf        = {float(target_vf):.6f}")
    print(f"  logit(target_vf) = {float(logit(target_vf)):.6f}")
    print(f"  design min       = {float(jnp.min(design)):.6f}")
    print(f"  design max       = {float(jnp.max(design)):.6f}")
    print(f"  design mean      = {float(jnp.mean(design)):.6f}")
    print(f"  design std       = {float(jnp.std(design)):.6f}")
    print(f"  design range     = {float(jnp.max(design) - jnp.min(design)):.6f}")

    b1 = logit(target_vf) - jnp.max(design)
    b2 = logit(target_vf) - jnp.min(design)
    bounds = jnp.asarray([b1, b2])
    lb, ub = jnp.min(bounds), jnp.max(bounds)

    print(f"\n  b1 (logit - max) = {float(b1):.6f}")
    print(f"  b2 (logit - min) = {float(b2):.6f}")
    print(f"  lb (before hack) = {float(lb):.6f}")
    print(f"  ub (before hack) = {float(ub):.6f}")
    print(f"  gap (before hack)= {float(ub - lb):.6f}")

    lb_hack = lb - 1e-3
    ub_hack = ub + 1e-3
    print(f"  lb (after hack)  = {float(lb_hack):.6f}")
    print(f"  ub (after hack)  = {float(ub_hack):.6f}")
    print(f"  gap (after hack) = {float(ub_hack - lb_hack):.6f}")

    # Evaluate the volume violation function at the bounds
    def volume_violation(b):
        return float(jnp.mean(jax.nn.sigmoid(design + b)) - target_vf)

    f_lb = volume_violation(lb_hack)
    f_ub = volume_violation(ub_hack)
    f_mid = volume_violation((lb_hack + ub_hack) / 2)

    print(f"\n  f(lb) = {f_lb:.8f}")
    print(f"  f(ub) = {f_ub:.8f}")
    print(f"  f(mid)= {f_mid:.8f}")
    print(f"  sign change?  {f_lb * f_ub < 0}")

    if f_lb * f_ub >= 0:
        print("\n  ** NO SIGN CHANGE — bisection will fail! **")
        # Search for a wider range that does contain the root
        for width in [0.01, 0.1, 1.0, 5.0, 10.0, 50.0]:
            test_lb = lb - width
            test_ub = ub + width
            f_test_lb = volume_violation(test_lb)
            f_test_ub = volume_violation(test_ub)
            has_root = f_test_lb * f_test_ub < 0
            print(
                f"     width=±{width:6.2f}: f(lb)={f_test_lb:+.6f}, "
                f"f(ub)={f_test_ub:+.6f}, sign_change={has_root}"
            )
            if has_root:
                print(f"     -> Bounds ±{width} would work!")
                break

    # Try running the actual filter
    print("\n  Attempting actual bisection...")
    try:
        bisection = optx.Bisection(atol=1e-3, rtol=1e-3)

        def volume_violation_fn(y, args):
            return jnp.mean(jax.nn.sigmoid(args + y)) - target_vf

        b = optx.root_find(
            fn=volume_violation_fn,
            solver=bisection,
            y0=(lb_hack + ub_hack) / 2.0,
            args=design,
            options=dict(lower=lb_hack, upper=ub_hack),
            max_steps=750,
            throw=False,
        )
        result = jax.nn.sigmoid(design + b.value)
        print(f"  Bisection result code: {b.result}")
        print(f"  b.value = {float(b.value):.6f}")
        print(f"  Result mean VF = {float(jnp.mean(result)):.6f}")
    except Exception as e:
        print(f"  Bisection FAILED: {type(e).__name__}: {e}")


def debug_design_parameterisation(
    model, sample, domain_shape, relative_r_min, inner_filter
):
    """Run the design parameterisation step by step with diagnostics."""
    coords = get_grid_coords(domain_shape)
    r_min = relative_r_min * domain_shape[0]
    density_filter = partial(cone_filter, domain_shape=domain_shape, r_min=r_min)

    params, static = eqx.partition(model, inner_filter)
    combined_model = eqx.combine(params, static)

    target_vf = float(sample["target_vf"])

    # Condition on strain energy
    e = sample["strain_energy"].reshape(-1, 1)
    input = jnp.concatenate([coords, e], axis=1)

    print(f"\nInput shape: {input.shape}")
    print(f"Target VF: {target_vf:.6f}")

    # Step 1: Model output
    rho_raw = eqx.filter_vmap(combined_model)(input)
    print(f"\n--- After model output ---")
    print(
        f"  shape={rho_raw.shape}, min={float(jnp.min(rho_raw)):.6f}, "
        f"max={float(jnp.max(rho_raw)):.6f}, mean={float(jnp.mean(rho_raw)):.6f}, "
        f"std={float(jnp.std(rho_raw)):.6f}"
    )

    # Step 2: Scale by 10
    rho_scaled = rho_raw * 10.0
    print(f"\n--- After *10 scaling ---")
    print(
        f"  min={float(jnp.min(rho_scaled)):.6f}, "
        f"max={float(jnp.max(rho_scaled)):.6f}, mean={float(jnp.mean(rho_scaled)):.6f}, "
        f"std={float(jnp.std(rho_scaled)):.6f}"
    )

    # Step 3: Cone filter
    rho_filtered = density_filter(rho_scaled)
    print(f"\n--- After cone filter ---")
    print(
        f"  min={float(jnp.min(rho_filtered)):.6f}, "
        f"max={float(jnp.max(rho_filtered)):.6f}, mean={float(jnp.mean(rho_filtered)):.6f}, "
        f"std={float(jnp.std(rho_filtered)):.6f}"
    )

    # Step 4: Hoyer filter (with diagnostics)
    debug_hoyer_filter(rho_filtered, target_vf, label="(after cone filter)")


def main():
    parser = argparse.ArgumentParser(description="Debug Hoyer filter failures")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        default=[453, 810],
        help="Sample IDs to debug",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="test_cr_ood",
        help="Dataset name",
    )
    args = parser.parse_args()

    # Load configs using Hydra
    config_dir = str(Path(__file__).resolve().parent / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_test = compose(
            config_name="meta_test_local", overrides=[f"dataset={args.dataset}"]
        )

    cfg_train = __import__("omegaconf").OmegaConf.load(
        join(cfg_test.model_path, ".hydra/config.yaml")
    )

    # Dataset config
    root_path = Path(__file__).resolve().parents[2]
    data_path = root_path / "data" / "to"
    dataset_cfg = __import__("omegaconf").OmegaConf.load(
        data_path / f"{args.dataset}.yaml"
    )
    domain_shape = (dataset_cfg.Ny, dataset_cfg.Nx)

    # Load model
    base_model_partial = instantiate(cfg_train.base_model)
    model_key = instantiate(cfg_train.model_key)
    base_model = base_model_partial(key=model_key)

    print(f"Loading model from {cfg_test.model_path}")
    model = load_learned_model(base_model, cfg_test.model_path)

    # Get filters
    from metatopia.learners import get_filters

    inner_filter, _ = get_filters(name="default", model=base_model)

    # Debug each failing sample
    data_dir = data_path / args.dataset
    for sample_id in args.ids:
        print(f"\n{'#' * 70}")
        print(f"# DEBUGGING SAMPLE ID: {sample_id}")
        print(f"{'#' * 70}")

        sample = load_sample(data_dir, sample_id)
        print(f"Loaded sample {sample_id}: target_vf={float(sample['target_vf']):.6f}")

        debug_design_parameterisation(
            model,
            sample,
            domain_shape,
            cfg_test.top_opt.relative_r_min,
            inner_filter,
        )


if __name__ == "__main__":
    main()
