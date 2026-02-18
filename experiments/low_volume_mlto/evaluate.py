"""
Quick evaluation: compare initial designs from two trained models side-by-side.

Usage:
    python evaluate.py \
        low_vf_model_path=/path/to/low_vf/run \
        full_model_path=/path/to/full/run \
        [task_ids='[0,1,2]']
"""

import sys
from os.path import join
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hydra.utils import instantiate
from metatopia.dataset.to import get_iterator_fn
from metatopia.utils import BIG_FIG, get_grid_coords, plot_design
from omegaconf import DictConfig, OmegaConf


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meta_neural_to"))
from common import get_design_parameterisation, load_learned_model  # noqa: E402

jax.config.update("jax_enable_x64", True)


def get_initial_design(
    model, coords, design_parameterisation, sample, condition_on_strain_energy
):
    """Compute the design a model produces before any adaptation."""
    if condition_on_strain_energy:
        e = sample["strain_energy"].reshape(-1, 1)
        input = jnp.concatenate([coords, e], axis=1)
    else:
        input = coords

    params, static = eqx.partition(model, eqx.is_array)
    rho = design_parameterisation(input, sample, params, static)
    return np.array(rho)


def load_model_from_run(run_path: str):
    """Load a trained model and its config from a Hydra run directory."""
    cfg = OmegaConf.load(join(run_path, ".hydra/config.yaml"))
    base_model_partial = instantiate(cfg.base_model)
    model_key = instantiate(cfg.model_key)
    base_model = base_model_partial(key=model_key)
    learned_model = load_learned_model(base_model, run_path)
    return learned_model, cfg


@hydra.main(version_base=None, config_path="conf", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    root_path = Path(__file__).resolve().parents[2]
    data_path = root_path / "data" / "to"

    # Load both models
    low_vf_model, low_vf_cfg = load_model_from_run(cfg.low_vf_model_path)
    full_model, full_cfg = load_model_from_run(cfg.full_model_path)

    # Setup domain (both models share the same domain)
    dataset_cfg = OmegaConf.load(data_path / f"{cfg.dataset.name}.yaml")
    domain_shape = (dataset_cfg.Ny, dataset_cfg.Nx)
    coords = get_grid_coords(domain_shape)

    design_param = get_design_parameterisation(
        domain_shape, cfg.top_opt.relative_r_min
    )

    # Load tasks from the low-vf dataset
    iterator_fn = get_iterator_fn(
        path=data_path / cfg.dataset.name,
        seed=cfg.dataset.seed,
    )
    iterator = iterator_fn(batch_size=1)

    # Collect tasks: use specific IDs if provided, otherwise grab the first N
    import jax.tree as jt

    n_tasks = cfg.n_tasks
    task_ids = list(cfg.task_ids) if cfg.task_ids is not None else None
    tasks = {}

    for sample in iterator:
        task_id = int(sample["id"][0])
        if task_ids is None or task_id in task_ids:
            tasks[task_id] = jt.map(lambda x: x[0], sample)
        if task_ids is not None and len(tasks) == len(task_ids):
            break
        if task_ids is None and len(tasks) >= n_tasks:
            break

    if not tasks:
        print("No matching tasks found.")
        return

    # Use insertion-order keys as the iteration order
    task_ids = list(tasks.keys())

    # Create results directory
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    for task_id in task_ids:
        sample = tasks[task_id]
        vf = float(sample["target_vf"])

        # Get initial designs from both models
        design_low_vf = get_initial_design(
            low_vf_model, coords, design_param, sample,
            condition_on_strain_energy=(low_vf_cfg.base_model.in_features == 3),
        )
        design_full = get_initial_design(
            full_model, coords, design_param, sample,
            condition_on_strain_energy=(full_cfg.base_model.in_features == 3),
        )

        # Build the problem dict for boundary condition plotting
        problem = {
            "forces": np.array(sample["forces"]),
            "normals": np.array(sample["normals"]),
        }

        # Plot side-by-side
        fig, axes = plt.subplots(
            1, 2,
            figsize=(2 * BIG_FIG, BIG_FIG),
            layout="constrained",
        )

        plot_design(
            design_low_vf, problem,
            ax=axes[0], colorbar=False,
            title=f"Low-VF model (VF={vf:.2f})",
        )
        plot_design(
            design_full, problem,
            ax=axes[1], colorbar=False,
            title=f"Full model (VF={vf:.2f})",
        )

        save_path = results_dir / f"task_{task_id}.svg"
        fig.savefig(save_path, format="svg")
        plt.close(fig)
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
