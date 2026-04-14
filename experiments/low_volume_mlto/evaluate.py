"""
Evaluate: compare two trained models side-by-side.

Produces per-task subfolder results/task_{id}/:
  - init.svg          — initial designs (low-VF vs full)
  - final.svg         — final designs after adaptation
  - convergence.svg   — loss vs. iteration
  - landscape_1d.svg  — 1D loss landscape along the optimization direction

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
import jax.tree as jt
import matplotlib as mpl
import matplotlib.pyplot as plt
import metatopia as mtp
import numpy as np
import optax
import seaborn as sns
from hydra.utils import instantiate
from metatopia.dataset.to import get_iterator_fn
from metatopia.learners import get_filters
from metatopia.solver import setup_solver_cvxopt
from metatopia.utils import BIG_FIG, get_grid_coords, plot_design
from omegaconf import DictConfig, OmegaConf


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meta_neural_to"))
from common import (  # noqa: E402  # isort: skip
    get_design_parameterisation,
    get_loss_fn,
    load_learned_model,
)

jax.config.update("jax_enable_x64", True)

# ── Matplotlib styling (matches loss_landscape.py) ───────────────────────────
plt.set_loglevel("ERROR")
MM = 0.0393701  # millimeter in inches

mpl.rcdefaults()
mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["axes.linewidth"] = 0.5
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["lines.linewidth"] = 1.0
mpl.rcParams["lines.markersize"] = 3

DPI = 300
FIG_WIDTH = 60 * MM  # 60 mm in inches

palette = sns.color_palette("Dark2")
sns.set_palette(palette)


# ── Model loading ─────────────────────────────────────────────────────────────


def load_model_from_run(run_path: str):
    """Load a trained model and its config from a Hydra run directory."""
    cfg = OmegaConf.load(join(run_path, ".hydra/config.yaml"))
    base_model_partial = instantiate(cfg.base_model)
    model_key = instantiate(cfg.model_key)
    base_model = base_model_partial(key=model_key)
    learned_model = load_learned_model(base_model, run_path)
    return learned_model, cfg


def _condition_on_strain_energy(cfg) -> bool:
    return (
        hasattr(cfg.base_model, "in_features") and cfg.base_model.in_features == 3
    )


# ── Design extraction ─────────────────────────────────────────────────────────


def _model_input(coords, sample, condition_on_strain_energy):
    if condition_on_strain_energy:
        e = sample["strain_energy"].reshape(-1, 1)
        return jnp.concatenate([coords, e], axis=1)
    return coords


def get_design_from_params(params, static, design_param, coords, sample, cse):
    """Extract a design array from an already-partitioned (params, static) pair."""
    rho = design_param(_model_input(coords, sample, cse), sample, params, static)
    return np.array(rho)


def get_initial_design(model, coords, design_param, sample, cse):
    """Compute the design a model produces before any adaptation."""
    params, static = eqx.partition(model, eqx.is_array)
    return get_design_from_params(params, static, design_param, coords, sample, cse)


# ── Adaptation ────────────────────────────────────────────────────────────────


def adapt_model(params, static, loss_fn, sample, n_steps, lr):
    """Run n_steps of Adam adaptation; return final params and per-step losses."""
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @eqx.filter_jit
    def step_fn(params, opt_state):
        (loss, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, static, sample
        )
        updates, new_opt_state = opt.update(grads, opt_state)
        return eqx.apply_updates(params, updates), new_opt_state, loss

    losses = []
    for i in range(n_steps):
        params, opt_state, loss = step_fn(params, opt_state)
        losses.append(float(loss))
        if (i + 1) % 50 == 0 or i == 0:
            mtp.logger.info(f"  Step {i + 1}/{n_steps}, loss={loss:.4f}")

    return params, losses


# ── 1D landscape ──────────────────────────────────────────────────────────────


def compute_1d_landscape(
    init_params,
    final_params,
    static,
    sample,
    loss_fn,
    alpha_min=0.0,
    alpha_max=1.0,
    n_points=200,
):
    """Evaluate loss along theta(a) = theta_init + a*(theta_final - theta_init)."""
    direction = jt.map(lambda f, i: f - i, final_params, init_params)

    @eqx.filter_jit
    def eval_alpha(alpha):
        perturbed = jt.map(lambda i, d: i + alpha * d, init_params, direction)
        loss, _ = loss_fn(perturbed, static, sample)
        return loss

    alphas = np.linspace(alpha_min, alpha_max, n_points)
    mtp.logger.info(f"  Scanning 1D landscape ({n_points} points)...")
    losses = [float(eval_alpha(jnp.array(a))) for a in alphas]
    return alphas, np.array(losses)


# ── Plotting ──────────────────────────────────────────────────────────────────


def plot_designs(design_low_vf, design_full, problem, vf, stage, task_dir):
    """Plot two designs side-by-side. stage is 'Init' or 'Final'."""
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * BIG_FIG, BIG_FIG), layout="constrained"
    )
    plot_design(
        design_low_vf, problem,
        ax=axes[0], colorbar=False,
        title=f"Low-VF model — {stage} (VF={vf:.2f})",
    )
    plot_design(
        design_full, problem,
        ax=axes[1], colorbar=False,
        title=f"Full model — {stage} (VF={vf:.2f})",
    )
    save_path = task_dir / f"{stage.lower()}.svg"
    fig.savefig(save_path, format="svg")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_convergence(losses_low_vf, losses_full, task_dir):
    colors = sns.color_palette()
    fig, ax = plt.subplots(
        figsize=(FIG_WIDTH, FIG_WIDTH),
        subplot_kw=dict(box_aspect=1),
        layout="constrained",
    )
    ax.plot(
        np.arange(1, len(losses_low_vf) + 1), losses_low_vf,
        color=colors[0], label="Low-VF model",
    )
    ax.plot(
        np.arange(1, len(losses_full) + 1), losses_full,
        color=colors[1], label="Full model",
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Loss vs. Iteration")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(1, max(len(losses_low_vf), len(losses_full)))

    save_path = task_dir / "convergence.svg"
    fig.savefig(save_path, format="svg", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_landscape_1d(
    alphas_low_vf, losses_low_vf, alphas_full, losses_full, task_dir
):
    colors = sns.color_palette()
    fig, ax = plt.subplots(
        figsize=(FIG_WIDTH, FIG_WIDTH),
        subplot_kw=dict(box_aspect=1),
        layout="constrained",
    )
    ax.plot(alphas_low_vf, losses_low_vf, color=colors[0], label="Low-VF model")
    ax.plot(alphas_full, losses_full, color=colors[1], label="Full model")
    ax.set_xlabel(r"Interpolation $\beta$ (0=Init, 1=Final)")
    ax.set_ylabel("Loss")
    ax.set_title("1D Loss Landscape")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(alphas_low_vf[0], alphas_low_vf[-1])

    save_path = task_dir / "landscape_1d.svg"
    fig.savefig(save_path, format="svg", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────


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

    # Per-model design parameterisations (may differ in r_min)
    design_param_low_vf = get_design_parameterisation(
        domain_shape, low_vf_cfg.top_opt.relative_r_min
    )
    design_param_full = get_design_parameterisation(
        domain_shape, full_cfg.top_opt.relative_r_min
    )

    # Solver and loss functions
    solver = setup_solver_cvxopt(**dataset_cfg)
    cond_low_vf = _condition_on_strain_energy(low_vf_cfg)
    cond_full = _condition_on_strain_energy(full_cfg)

    loss_fn_low_vf = get_loss_fn(
        solver, coords, design_param_low_vf,
        condition_on_strain_energy=cond_low_vf, kind="standard",
    )
    loss_fn_full = get_loss_fn(
        solver, coords, design_param_full,
        condition_on_strain_energy=cond_full, kind="standard",
    )

    # Partition models into (adaptable params, static) using each model's filter
    inner_filter_low_vf, _ = get_filters(
        name=low_vf_cfg.filter_name, model=low_vf_model
    )
    inner_filter_full, _ = get_filters(
        name=full_cfg.filter_name, model=full_model
    )
    init_params_low_vf, static_low_vf = eqx.partition(
        low_vf_model, inner_filter_low_vf
    )
    init_params_full, static_full = eqx.partition(full_model, inner_filter_full)

    # Load tasks
    iterator_fn = get_iterator_fn(
        path=data_path / cfg.dataset.name,
        seed=cfg.dataset.seed,
    )
    iterator = iterator_fn(batch_size=1)

    n_tasks = cfg.n_tasks
    task_ids = list(cfg.task_ids) if cfg.task_ids is not None else None
    vf_min, vf_max = (
        (cfg.vf_range[0], cfg.vf_range[1]) if cfg.vf_range is not None else (None, None)
    )
    tasks = {}

    for sample in iterator:
        task_id = int(sample["id"][0])
        vf = float(sample["target_vf"][0])

        # Apply VF range filter
        if vf_min is not None and not (vf_min <= vf <= vf_max):
            continue

        if task_ids is None or task_id in task_ids:
            tasks[task_id] = jt.map(lambda x: x[0], sample)
        if task_ids is not None and len(tasks) == len(task_ids):
            break
        if task_ids is None and len(tasks) >= n_tasks:
            break

    if not tasks:
        print("No matching tasks found.")
        return

    task_ids = list(tasks.keys())

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    n_steps = cfg.adaptation.n_steps
    lr = cfg.adaptation.lr
    n_points = cfg.landscape.n_points
    alpha_min = cfg.landscape.alpha_min
    alpha_max = cfg.landscape.alpha_max

    for task_id in task_ids:
        sample = tasks[task_id]
        vf = float(sample["target_vf"])
        mtp.logger.info(f"\n=== Task {task_id}  (VF={vf:.3f}) ===")

        task_dir = results_dir / f"task_{task_id}"
        task_dir.mkdir(exist_ok=True)

        problem = {
            "forces": np.array(sample["forces"]),
            "normals": np.array(sample["normals"]),
        }

        # 1. Initial designs
        design_low_vf_init = get_initial_design(
            low_vf_model, coords, design_param_low_vf, sample, cond_low_vf
        )
        design_full_init = get_initial_design(
            full_model, coords, design_param_full, sample, cond_full
        )
        plot_designs(
            design_low_vf_init, design_full_init, problem, vf, "Init", task_dir
        )

        # 2. Adaptation
        mtp.logger.info(f"Adapting low-VF model ({n_steps} steps)...")
        final_params_low_vf, losses_low_vf = adapt_model(
            init_params_low_vf, static_low_vf, loss_fn_low_vf, sample, n_steps, lr
        )
        mtp.logger.info(f"Adapting full model ({n_steps} steps)...")
        final_params_full, losses_full = adapt_model(
            init_params_full, static_full, loss_fn_full, sample, n_steps, lr
        )
        plot_convergence(losses_low_vf, losses_full, task_dir)

        # 3. Final designs
        design_low_vf_final = get_design_from_params(
            final_params_low_vf, static_low_vf,
            design_param_low_vf, coords, sample, cond_low_vf,
        )
        design_full_final = get_design_from_params(
            final_params_full, static_full,
            design_param_full, coords, sample, cond_full,
        )
        plot_designs(
            design_low_vf_final, design_full_final, problem, vf, "Final", task_dir
        )

        # 4. 1D loss landscape
        mtp.logger.info("Computing 1D landscapes...")
        alphas_low_vf, landscape_low_vf = compute_1d_landscape(
            init_params_low_vf, final_params_low_vf,
            static_low_vf, sample, loss_fn_low_vf,
            alpha_min, alpha_max, n_points,
        )
        alphas_full, landscape_full = compute_1d_landscape(
            init_params_full, final_params_full,
            static_full, sample, loss_fn_full,
            alpha_min, alpha_max, n_points,
        )
        plot_landscape_1d(
            alphas_low_vf, landscape_low_vf,
            alphas_full, landscape_full,
            task_dir,
        )


if __name__ == "__main__":
    main()
