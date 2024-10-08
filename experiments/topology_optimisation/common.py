"""
Common functions used for running topology optimisation experiments.
"""

import os
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import equinox as eqx
import equinox.internal as eqxi
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import numpy as np
import pandas as pd
from jaxtyping import PyTree
from metatopia.models import get_design_parameterisation, get_init_hparams
from metatopia.utils import (
    append_final_results,
    plot_design_gallery,
    plot_meta_losses,
    plot_performance_profiles,
    plot_test_designs,
)


jax.config.update("jax_enable_x64", True)

absolute_path = os.path.dirname(__file__)


###############################################################################
# Custom object for storing results
###############################################################################
class TopOptResult(eqx.Module):
    """
    A generic container for storing the results of a TopOpt problem.
    """

    compliance: float
    volume: float


###############################################################################
# Loss functions
###############################################################################


def _threshold_design(rho: jax.Array, target_vf: float) -> jax.Array:
    k = jnp.floor(np.size(rho) * target_vf).astype(int)

    rho_f = rho.flatten()
    _, indices = jax.lax.top_k(rho_f, k)
    rho_t = jnp.zeros_like(rho_f)
    rho_t = rho_t.at[indices].set(1.0)
    rho_t = rho_t.reshape(rho.shape)
    return rho_t


def threshold_design(rho, problem):
    def _threshold_fn_host(rho, target_vf):
        rho = _threshold_design(rho, target_vf)

        return rho.astype(rho.dtype)

    result_shape_dtypes = jax.ShapeDtypeStruct(
        jnp.broadcast_shapes(rho.shape), rho.dtype
    )

    return jax.pure_callback(
        _threshold_fn_host,
        result_shape_dtypes,
        rho,
        problem["target_vf"],
        vectorized=False,
    )


def get_loss_functions(
    solver: Any,
    coords: jax.Array,
    design_parameterisation: Callable,
    strain_energy_input: bool,
    threshold: bool = False,
) -> Tuple[Callable, Callable]:

    ####################################################################

    def _inner_loss(
        params: PyTree,
        static: PyTree,
        hparams: PyTree,
        sample: PyTree,
    ):
        if strain_energy_input:
            e = sample["strain_energy"].reshape(-1, 1)
            input = jnp.concatenate([coords, e], axis=1)
        else:
            input = coords

        rho, hparams = design_parameterisation(
            input, sample, params, static, hparams
        )

        if threshold:
            rho = threshold_design(rho, sample)

        compliance = solver(rho, sample)
        loss = compliance / sample["reference_compliance"]

        volume = jnp.mean(rho)
        results = TopOptResult(compliance=compliance, volume=volume)

        return loss, (hparams, results)

    return _inner_loss, _inner_loss


###############################################################################
# Data iterators
###############################################################################
def get_iterator_fn(path, seed):
    return mtp.dataset.get_iterator_fn(os.path.join(absolute_path, path), seed)


def get_meta_train_iterator_fns(cfg_eval) -> Tuple[Callable, Callable]:
    # Note that the datasets are shuffled using the same seed
    train_iterator_fn = get_iterator_fn(
        cfg_eval.dataset.train_path, cfg_eval.dataset.meta_train_seed
    )
    validation_iterator_fn = get_iterator_fn(
        cfg_eval.dataset.validation_path, cfg_eval.dataset.meta_train_seed
    )

    return train_iterator_fn, validation_iterator_fn


def get_meta_test_iterator(cfg_eval) -> Callable:
    test_iterator_fn = get_iterator_fn(
        cfg_eval.dataset.test_path, cfg_eval.dataset.meta_test_seed
    )
    return test_iterator_fn


###############################################################################
# Meta-testing
###############################################################################


class _OptState(eqx.Module):
    """
    A simple container for the state of an optimiser.
    """

    params: PyTree
    hparams: PyTree
    opt_state: PyTree
    step: int


# def adapt_until_convergence_w_state(
#     learner,
#     params: PyTree,
#     static: PyTree,
#     batch: Any,
#     steps: int,
#     min_steps: int,
#     tol: float,
#     threshold_loss_fn: Callable,
# ) -> Tuple[PyTree, jax.Array, PyTree]:

#     def _adapt_until_convergence(
#         params: PyTree,
#         static: PyTree,
#         sample: Any,
#         min_steps: int,
#         max_steps: int,
#     ):
#         """
#         Single task adaptation until convergence
#         """

#         def step(state: _OptState):
#             """Single inner loop step"""
#             (loss, metrics), grads = jax.value_and_grad(
#                 learner.inner_loss_fn, has_aux=True
#             )(state.params, static, sample)

#             updates, opt_state = learner.inner_opt.update(
#                 grads, state.opt_state
#             )
#             params = eqx.apply_updates(state.params, updates)

#             new_state = _OptState(
#                 params=params,
#                 opt_state=opt_state,
#                 step=state.step + 1,
#             )

#             return new_state, loss, metrics

#         def terminate_fn(loss, loss_prev, current_step, min_steps):
#             """
#             Termination condition. For now, just checks if the loss
#             has stabilised.
#             """
#             # Terminate if the loss has stabilised, or reached sufficient steps
#             scale = tol * (1 + jnp.abs(loss))
#             stagnated = jnp.abs(loss - loss_prev) / scale < 1.0
#             enough_steps = current_step > min_steps

#             return jnp.logical_and(stagnated, enough_steps)

#         def scan_fn(carry, _):
#             state_prev, loss_prev, metrics, terminate = carry

#             # Do a step
#             def no_op(state_prev):
#                 return state_prev, loss_prev, metrics

#             # Only do a step if we haven't terminated yet
#             state, loss, metrics = jax.lax.cond(
#                 terminate, no_op, step, state_prev
#             )

#             # Check if we should terminate
#             terminate = terminate_fn(loss, loss_prev, state.step, min_steps)

#             return (state, loss, metrics, terminate), (loss, metrics, state)

#         opt_state = learner.inner_opt.init(params)
#         init_state = _OptState(params=params, opt_state=opt_state, step=0)

#         init_metrics = TopOptResult(compliance=0.0, volume=0.0)

#         (adapted_state, _, _, _), (inner_losses, metrics, states) = eqxi.scan(
#             scan_fn,
#             (init_state, 0.0, init_metrics, False),
#             jnp.arange(max_steps),
#             kind="lax",
#         )

#         final_loss, final_metrics = learner.inner_loss_fn(
#             adapted_state.params, static, sample
#         )

#         # Loss for a thresholded design
#         final_loss_bw, _ = threshold_loss_fn(
#             adapted_state.params, static, sample
#         )

#         # Calculate the final loss and metrics.
#         inner_losses = append_final_results(inner_losses, final_loss)
#         inner_metrics = append_final_results(metrics, final_metrics)

#         # There is no need to run a separate evaluation step, as the final
#         # loss and metrics are already calculated in the inner loop.

#         return (
#             adapted_state,
#             (inner_losses, final_loss, final_loss_bw),
#             (inner_metrics, final_metrics, states),
#         )

#     (
#         adapted_state,
#         (inner_losses, outer_losses, losses_bw),
#         (inner_metrics, outer_metrics, states),
#     ) = eqx.filter_vmap(
#         _adapt_until_convergence, in_axes=(None, None, 0, None, None)
#     )(
#         params, static, batch, min_steps, steps
#     )

#     return (
#         (adapted_state, static),
#         (inner_losses, outer_losses, losses_bw),
#         (inner_metrics, outer_metrics, states),
#     )


def adapt_until_convergence(
    learner,
    params: PyTree,
    static: PyTree,
    hparams: PyTree,  # initial hparams
    batch: Any,
    steps: int,
    min_steps: int,
    tol: float,
    threshold_loss_fn: Callable,
) -> Tuple[PyTree, jax.Array, PyTree]:

    def _adapt_until_convergence(
        params: PyTree,
        static: PyTree,
        hparams: PyTree,
        sample: Any,
        min_steps: int,
        max_steps: int,
    ):
        """
        Single task adaptation until convergence
        """

        def step(state: _OptState):
            """Single inner loop step"""

            (loss, (hparams, metrics)), grads = jax.value_and_grad(
                learner.inner_loss_fn, has_aux=True
            )(state.params, static, state.hparams, sample)

            updates, opt_state = learner.inner_opt.update(
                grads, state.opt_state
            )

            params = eqx.apply_updates(state.params, updates)

            new_state = _OptState(
                params=params,
                opt_state=opt_state,
                step=state.step + 1,
                hparams=hparams,
            )

            return new_state, loss, metrics

        def terminate_fn(loss, loss_prev, current_step, min_steps):
            """
            Termination condition. For now, just checks if the loss
            has stabilised.
            """
            # Terminate if the loss has stabilised, or reached sufficient steps
            scale = tol * (1 + jnp.abs(loss))
            stagnated = jnp.abs(loss - loss_prev) / scale < 1.0
            enough_steps = current_step > min_steps

            terminate = jnp.logical_and(stagnated, enough_steps)

            return terminate

        def scan_fn(carry, _):
            state_prev, loss_prev, metrics, terminate = carry

            # Do a step
            def no_op(state_prev):
                return state_prev, loss_prev, metrics

            # Only update if we haven't terminated yet
            state, loss, metrics = jax.lax.cond(
                terminate, no_op, step, state_prev
            )

            # Check if we should terminate
            terminate = terminate_fn(loss, loss_prev, state.step, min_steps)

            return (state, loss, metrics, terminate), (loss, metrics)

        opt_state = learner.inner_opt.init(params)

        init_state = _OptState(
            params=params, opt_state=opt_state, step=0, hparams=hparams
        )

        init_metrics = TopOptResult(compliance=0.0, volume=0.0)

        (adapted_state, _, _, _), (inner_losses, metrics) = eqxi.scan(
            scan_fn,
            (init_state, 0.0, init_metrics, False),
            jnp.arange(max_steps),
            kind="lax",
        )

        final_loss, (_, final_metrics) = learner.inner_loss_fn(
            adapted_state.params, static, adapted_state.hparams, sample
        )

        # Loss for a thresholded design
        final_loss_bw, _ = threshold_loss_fn(
            adapted_state.params, static, adapted_state.hparams, sample
        )

        # Calculate the final loss and metrics.
        inner_losses = append_final_results(inner_losses, final_loss)
        inner_metrics = append_final_results(metrics, final_metrics)

        # There is no need to run a separate evaluation step, as the final
        # loss and metrics are already calculated in the inner loop.

        return (
            adapted_state,
            (inner_losses, final_loss, final_loss_bw),
            (inner_metrics, final_metrics),
        )

    (
        adapted_state,
        (inner_losses, outer_losses, losses_bw),
        (inner_metrics, outer_metrics),
    ) = eqx.filter_vmap(
        _adapt_until_convergence, in_axes=(None, None, None, 0, None, None)
    )(
        params, static, hparams, batch, min_steps, steps
    )

    return (
        (adapted_state, static),
        (inner_losses, outer_losses, losses_bw),
        (inner_metrics, outer_metrics),
    )


def initialise_results_dict(n_inits):
    results = {
        "steps_meta": [],
        "loss_meta": [],
        "bw_loss_meta": [],
        "compliance_meta": [],
        "target_vf": [],
        "id": [],
    }

    for i in range(n_inits):
        results[f"steps_std_{i}"] = []
        results[f"loss_std_{i}"] = []
        results[f"bw_loss_std_{i}"] = []
        results[f"compliance_std_{i}"] = []

    return results


def flatten_and_extend(results_dict, key, values):
    results_dict[key].extend(np.array(values).flatten())


def initalise_standard_models(n_inits, cfg_init, learner):
    """
    Returns a dictionary of random model initialisations
    """
    keys = jr.split(jr.PRNGKey(5), n_inits)
    models = []

    for i in range(n_inits):
        model_std = mtp.models.get_model_by_name(cfg_init.base_model.name)(
            key=keys[i], **cfg_init.base_model.hyperparameters
        )

        models.append(model_std)

    return models


def log_meta_testing_info(cfg_eval, cfg_train, meta_test_size):
    msg = (
        f"Meta-testing on {meta_test_size} tasks "
        f"for {cfg_eval.meta_test_steps} inner steps."
    )
    if cfg_train:
        msg += (
            f" Original training used {cfg_train.meta_learner.inner_steps}"
            " inner steps."
        )
    mtp.logger.info(msg)


def warn_if_not_divisible(meta_test_size, meta_test_batch_size):
    if meta_test_size % meta_test_batch_size != 0:
        mtp.logger.warning(
            f"Warning: meta_test_size ({meta_test_size}) is not divisible "
            f"by meta_test_batch_size ({meta_test_batch_size}). "
            "Tasks that do not fill the batch will be skipped."
        )


def load_model(
    generic_model: PyTree,
    generic_learner: PyTree,
    load_checkpoint: str,
):

    if not os.path.isdir(load_checkpoint):
        raise FileNotFoundError(
            "The specified load_checkpoint directory does "
            f"not exist: {load_checkpoint}"
        )

    learner = eqx.tree_deserialise_leaves(
        f"{load_checkpoint}/learner.eqx", generic_learner
    )

    learned_model = eqx.tree_deserialise_leaves(
        f"{load_checkpoint}/learned_model.eqx", generic_model
    )

    with open(f"{load_checkpoint}/meta_losses.npy", "rb") as f:
        meta_losses = jnp.load(f)

    return learner, learned_model, meta_losses


def process_meta_test_batch(
    batch: PyTree,
    model_meta: PyTree,
    models_std: List[PyTree],
    results: Dict[str, List],
    learner: PyTree,
    cfg_eval: Any,
    threshold_loss_fn: Callable,
):
    # Common keywords
    common_kwds = {
        "learner": learner,
        "tol": cfg_eval.convergence_tol,
        "steps": cfg_eval.meta_test_steps,
        "min_steps": cfg_eval.meta_test_steps_min,
        "threshold_loss_fn": threshold_loss_fn,
        "hparams": get_init_hparams(),
    }

    params_meta, static_meta = eqx.partition(
        model_meta, learner.context_filter
    )

    # Adaptation for meta-learned model
    (
        (adapted_state_meta, static_meta),
        (_, losses_meta, losses_meta_bw),
        (metrics_inner_meta, metrics_outer_meta),
    ) = adapt_until_convergence(
        params=params_meta, static=static_meta, batch=batch, **common_kwds
    )

    # Accumulate results in the dictionary
    flatten_and_extend(results, "steps_meta", adapted_state_meta.step)
    flatten_and_extend(results, "loss_meta", losses_meta)
    flatten_and_extend(results, "bw_loss_meta", losses_meta_bw)
    flatten_and_extend(
        results, "compliance_meta", metrics_outer_meta.compliance
    )

    # Adaptation for standard models (multiple initialisations)
    for idx, model in enumerate(models_std):
        params_std, static_std = eqx.partition(model, learner.context_filter)
        (
            (adapted_state_std, _),
            (_, losses_std, losses_std_bw),
            (metrics_std_inner, metrics_std_outer),
        ) = adapt_until_convergence(
            params=params_std,
            static=static_std,
            batch=batch,
            **common_kwds,
        )

        flatten_and_extend(results, f"steps_std_{idx}", adapted_state_std.step)
        flatten_and_extend(results, f"loss_std_{idx}", losses_std)
        flatten_and_extend(results, f"bw_loss_std_{idx}", losses_std_bw)
        flatten_and_extend(
            results, f"compliance_std_{idx}", metrics_std_outer.compliance
        )

    flatten_and_extend(results, "id", batch["id"])
    flatten_and_extend(results, "target_vf", metrics_outer_meta.volume)

    return results


def select_tree_index(tree, idx):
    idx = int(idx)
    return jt.map(lambda x: x[idx], tree)


def create_animation(
    learner,
    learned_model,
    meta_losses,
    cfg_eval,
    cfg_train,
    coords: jax.Array,
    cfg_init=None,  # used when tested init is different from the learned model
    threshold_loss_fn: Callable = None,
    plot_results: bool = True,
    problem_id: int = 0,
):
    """
    This function is used both to run meta-testing after training and
    separately, e.g. to evaluate the performance of a pre-trained model
    on a new dataset. The process is sequential in nature to prevent
    OOM errors.
    """

    # Step 0. Set up a test iterator
    meta_test_batch_size = cfg_eval.meta_test_batch_size
    n_inits = cfg_eval.n_inits

    meta_test_iterator_fn = get_meta_test_iterator(cfg_eval)
    meta_test_iterator = meta_test_iterator_fn(batch_size=meta_test_batch_size)

    meta_test_size = (
        cfg_eval.meta_test_size
        or len(meta_test_iterator) * meta_test_batch_size
    )

    # Step 1. Initialise the standard models
    standard_models = initalise_standard_models(
        n_inits, cfg_init if cfg_init else cfg_train, learner
    )

    warn_if_not_divisible(meta_test_size, meta_test_batch_size)

    save_path = (
        cfg_eval.load_checkpoint
        if cfg_eval.load_checkpoint
        else hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    )

    # Save the results to csv
    animations_path = Path(save_path) / cfg_eval.dataset.name / "animations"
    animations_path.mkdir(parents=True, exist_ok=True)

    # Recreate the data loader
    meta_test_iterator_new = meta_test_iterator_fn(batch_size=1)

    for batch in meta_test_iterator_new:
        # Choose by matching the problem_id
        if jnp.isclose(batch["id"], problem_id):
            selected_batch = batch
            break

    # Partition the standard models
    best_std_model = standard_models[0]

    params_best_std, static_std_best = eqx.partition(
        best_std_model, learner.context_filter
    )

    # Partition the meta model
    params_meta, static_meta = eqx.partition(
        learned_model, learner.context_filter
    )

    # Common keywords
    common_kwds = {
        "tol": cfg_eval.convergence_tol,
        "steps": cfg_eval.meta_test_steps,
        "learner": learner,
        "batch": selected_batch,
        "min_steps": cfg_train.meta_learner.inner_steps,
        "threshold_loss_fn": threshold_loss_fn,
    }

    # Perform adaptation for the best and worst performers
    (
        (adapted_state_meta, static),
        (_, losses_meta, _),
        (metrics_inner_meta, metrics_outer_meta, states_meta),
    ) = adapt_until_convergence_w_state(
        params=params_meta, static=static_meta, **common_kwds
    )

    (
        (adapted_state_std_best, static),
        (_, losses_std_best, _),
        (metrics_inner_std_best, metrics_outer_std_best, states_std_best),
    ) = adapt_until_convergence_w_state(
        params=params_best_std,
        static=static_std_best,
        **common_kwds,
    )

    design_parameterisation = get_design_parameterisation(cfg_eval)

    # Generate designs for plotting
    @partial(jax.vmap, in_axes=(None, None, 0))
    def multi_generate_design(params, static, sample):
        if cfg_train.strain_energy_input:
            e = sample["strain_energy"].reshape(-1, 1)
            input = jnp.concatenate([coords, e], axis=1)
        else:
            input = coords

        return design_parameterisation(
            input,
            sample,
            params,
            static,
        )

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import seaborn as sns

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    axs = [ax1, ax2, ax3]

    colors = sns.color_palette()
    meta_color = colors[0]
    std_color = colors[1]
    max_iters = cfg_eval.meta_test_steps

    steps_meta = adapted_state_meta.step
    steps_standard = adapted_state_std_best.step

    import matplotlib as mpl

    def plot_test_design(design, problem, ax):
        # Concatenate forces and supports
        Ny, Nx = design.shape
        x = np.arange(Nx + 1)
        y = np.arange(Ny + 1)

        cmap = mpl.cm.get_cmap("Dark2")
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
            rasterized=True,
        )

        # Add forces using quiver
        force = problem["forces"][0]

        force_indices = np.argwhere(np.any(force != 0, axis=2))

        Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
        Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

        base_Nx, base_Ny = 64, 64

        force_scatter = ax.scatter(
            force_indices[:, 0],
            force_indices[:, 1],
            linewidths=0,
            color=colors[1],
            label="Forces",
            zorder=2,
            s=50,
            clip_on=False,
        )

        force_quiver = ax.quiver(
            force_indices[:, 0],
            force_indices[:, 1],
            Fx,
            Fy,
            angles="xy",
            scale_units="xy",
            scale=0.15 * (base_Nx / Nx),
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

        x_scatter = ax.scatter(
            x_support_indices[:, 0],
            x_support_indices[:, 1],
            marker=6,
            s=200,
            linewidths=0,
            color=colors[0],
            label="X supports",
            zorder=2,
            alpha=0.7,
            clip_on=False,
        )

        y_scatter = ax.scatter(
            y_support_indices[:, 0],
            y_support_indices[:, 1],
            linewidths=0,
            marker=5,
            s=200,
            color=colors[3],
            label="Y supports",
            zorder=2,
            alpha=0.7,
            clip_on=False,
        )

        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.set_xticks([])

        ax.set_axisbelow(True)

        for k, spine in ax.spines.items():
            spine.set_zorder(0)

        return [im, force_scatter, force_quiver, x_scatter, y_scatter]

    def update(frame):
        artists = []
        # assiming the batch size of 1 (animating single problem)
        params_meta = jt.map(lambda x: x[0, frame], states_meta.params)
        params_std = jt.map(lambda x: x[0, frame], states_std_best.params)

        designs_meta = multi_generate_design(
            params_meta, static_meta, selected_batch
        )

        designs_std = multi_generate_design(
            params_std, static_std_best, selected_batch
        )

        for ax in axs:
            ax.clear()

        # Determine global min and max compliance values
        min_compliance = min(
            np.min(metrics_inner_meta.compliance[0]),
            np.min(metrics_inner_std_best.compliance[0]),
        )
        max_compliance = max(
            np.max(metrics_inner_meta.compliance[0]),
            np.max(metrics_inner_std_best.compliance[0]),
        )

        # Add some padding to the limits (e.g., 10% on log scale)
        y_min = min_compliance * 0.9
        y_max = max_compliance * 1.1

        axs[2].set_xlim(0, max_iters)
        axs[2].set_ylim(y_min, y_max)
        axs[2].set_xlabel("Iteration", fontsize=12)
        axs[2].set_ylabel("Compliance", fontsize=12)
        axs[2].set_yscale("log")

        # Plot topologies
        #######################################################################

        im1 = plot_test_design(designs_meta[0], selected_batch, axs[0])
        axs[0].set_title("Metatopia", fontsize=12, weight="bold", pad=30)
        im2 = plot_test_design(designs_std[0], selected_batch, axs[1])
        axs[1].set_title("Standard NRTO", fontsize=12, weight="bold", pad=30)

        artists.extend(im1)
        artists.extend(im2)

        #######################################################################

        # Color the spines
        for spine in axs[0].spines.values():
            spine.set_edgecolor(meta_color)
            spine.set_linewidth(3)

        for spine in axs[1].spines.values():
            spine.set_edgecolor(std_color)
            spine.set_linewidth(3)

        # axs[0].set_title("Metatopia", fontsize=12)
        # axs[1].set_title("Regular NRTO", fontsize=12)

        # Convergence plot
        iters = np.arange(frame + 1)

        # Plot Metatopia line
        meta_convergence_step = min(frame, steps_meta[0])
        (line_meta,) = axs[2].plot(
            iters[: meta_convergence_step + 1],
            metrics_inner_meta.compliance[0][: meta_convergence_step + 1],
            linewidth=3,
            color=meta_color,
            zorder=4,
            label="Metatopia",
        )

        # Plot Standard NRTO line
        std_convergence_step = min(frame, steps_standard[0])
        (line_std,) = axs[2].plot(
            iters[: std_convergence_step + 1],
            metrics_inner_std_best.compliance[0][: std_convergence_step + 1],
            linewidth=3,
            color=std_color,
            zorder=3,
            label="Standard NRTO",
        )

        # Add scatter points at current frame
        if frame <= steps_meta[0] + 1:
            scatter_meta = axs[2].scatter(
                frame,
                metrics_inner_meta.compliance[0][frame],
                edgecolor=meta_color,
                facecolor="white",
                zorder=5,
                s=50,
            )
        else:
            scatter_meta = axs[2].scatter(
                steps_meta[0],
                metrics_inner_meta.compliance[0][steps_meta[0]],
                edgecolor=meta_color,
                facecolor="white",
                zorder=5,
                s=50,
            )

        if frame <= steps_standard[0] + 1:
            scatter_std = axs[2].scatter(
                frame,
                metrics_inner_std_best.compliance[0][frame],
                edgecolor=std_color,
                color="white",
                zorder=4,
                s=50,
            )
        else:
            scatter_std = axs[2].scatter(
                steps_standard[0],
                metrics_inner_std_best.compliance[0][steps_standard[0]],
                edgecolor=std_color,
                color="white",
                zorder=4,
                s=50,
            )

        # Explicitly set tick label size for all axes
        for ax in axs:
            ax.tick_params(axis="both", which="major", labelsize=12)
            ax.tick_params(axis="both", which="minor", labelsize=12)

        # Formatting the convergence plot

        artists.extend([line_meta, line_std, scatter_meta, scatter_std])
        # axs[2].grid(True, which="both", ls="-", alpha=0.5)

        return artists

    # Create the animation
    frames = cfg_eval.meta_test_steps + 1
    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=True)

    from matplotlib.animation import FFMpegWriter, FuncAnimation

    # Save the animation as a GIF
    anim_path = animations_path / f"animation_{problem_id}.mp4"

    # Set up the FFmpeg writer
    writer = FFMpegWriter(fps=10, metadata=dict(artist="Me"), bitrate=1800)
    anim.save(anim_path, writer=writer)

    # anim.save(anim_path, writer="pillow", fps=10)

    mtp.logger.info(f"Saved animation to {anim_path}")

    plt.close(fig)


####
def run_meta_testing(
    learner,
    learned_model,
    meta_losses,
    cfg_eval,
    cfg_train,
    coords: jax.Array,
    cfg_init=None,  # used when tested init is different from the learned model
    threshold_loss_fn: Callable = None,
    plot_results: bool = True,
    start_from_batch: int = 0,
):
    """
    This function is used both to run meta-testing after training and
    separately, e.g. to evaluate the performance of a pre-trained model
    on a new dataset. The process is sequential in nature to prevent
    OOM errors.
    """

    # Step 0. Set up a test iterator
    meta_test_batch_size = cfg_eval.meta_test_batch_size
    n_inits = cfg_eval.n_inits

    meta_test_iterator_fn = get_meta_test_iterator(cfg_eval)
    meta_test_iterator = meta_test_iterator_fn(batch_size=meta_test_batch_size)

    meta_test_size = (
        cfg_eval.meta_test_size
        or len(meta_test_iterator) * meta_test_batch_size
    )
    n_batches = max(meta_test_size // meta_test_batch_size, 1)

    # Step 1. Initialise the standard models
    standard_models = initalise_standard_models(
        cfg_eval.n_inits, cfg_init if cfg_init else cfg_train, learner
    )

    log_meta_testing_info(cfg_eval, cfg_train, meta_test_size)
    warn_if_not_divisible(meta_test_size, meta_test_batch_size)

    results = initialise_results_dict(n_inits)

    ###########################################################################

    save_path = (
        cfg_eval.load_checkpoint
        if cfg_eval.load_checkpoint
        else hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    )

    # Save the results to csv
    results_path = Path(save_path) / cfg_eval.dataset.name / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    def save_results(results, name, save_path, checkpoint=False):
        df = pd.DataFrame(results)

        if checkpoint:
            save_path = save_path / "checkpoint"
            save_path.mkdir(parents=True, exist_ok=True)

        if name:
            filename = f"meta_test_{cfg_eval.meta_test_steps}_{name}.csv"
        else:
            filename = f"meta_test_{cfg_eval.meta_test_steps}.csv"

        df.to_csv(
            save_path / filename,
            index=False,
        )
        return df

    if cfg_eval.read_results:
        # Read the results from the csv
        df = pd.read_csv(
            results_path / f"meta_test_{cfg_eval.meta_test_steps}.csv"
        )

        try:
            mma_df = pd.read_csv(
                results_path / f"mma_test_{cfg_eval.meta_test_steps}.csv"
            )
        except FileNotFoundError:
            mma_df = None

    else:
        if start_from_batch != 0:
            mtp.logger.info(
                f"Resuming from the checkpoint at batch {start_from_batch + 1}"
            )
            results = pd.read_csv(
                results_path
                / "checkpoint"
                / f"meta_test_{cfg_eval.meta_test_steps}_chkp.csv"
            ).to_dict(orient="list")

        # Iterate over the whole meta-test set
        for batch_id in range(n_batches):
            if start_from_batch != 0 and batch_id + 1 < start_from_batch:
                meta_test_batch = mtp.dataset.get_next(meta_test_iterator)
                mtp.logger.info(
                    f"Skipping meta-test batch {batch_id + 1}/{n_batches}"
                )
                continue

            mtp.logger.info(
                f"Processing meta-test batch {batch_id + 1}/{n_batches}"
            )

            meta_test_batch = mtp.dataset.get_next(meta_test_iterator)

            # # Common keywords
            # common_kwds = {
            #     "tol": cfg_eval.convergence_tol,
            #     "steps": cfg_eval.meta_test_steps,
            #     "learner": learner,
            #     "min_steps": cfg_train.meta_learner.inner_steps,
            # }

            results = process_meta_test_batch(
                learner=learner,
                model_meta=learned_model,
                models_std=standard_models,
                batch=meta_test_batch,
                results=results,
                cfg_eval=cfg_eval,
                threshold_loss_fn=threshold_loss_fn,
            )

            # Save intermediate results - every batch
            if (batch_id + 1) % 1 == 0:
                save_results(
                    results,
                    "chkp",  # using the same name results in overwriting
                    results_path,
                    checkpoint=True,
                )

            # Convert the results to a DataFrame and save
            df = save_results(results, None, results_path, checkpoint=False)

    mtp.logger.info("Post-processing the results.")

    loss_std_means = df[[f"loss_std_{i}" for i in range(n_inits)]].mean()
    best_init_key = loss_std_means.idxmin()
    best_init_idx = int(best_init_key.split("_")[-1])

    mtp.logger.info(f"Test loss (meta): {df['loss_meta'].mean():.4f}")
    mtp.logger.info(
        f"Test loss (standard, best of {n_inits}): {df[best_init_key].mean():.4f}"
    )

    df["improvement"] = (
        100 * (df[best_init_key] - df["loss_meta"]) / df[best_init_key]
    )

    best_performer_idx = df["improvement"].idxmax()
    worst_performer_idx = df["improvement"].idxmin()

    median_performer_value = df["improvement"].median()
    median_performer_idx = (
        (df["improvement"] - median_performer_value).abs().idxmin()
    )

    selected_indices = [
        best_performer_idx,
        worst_performer_idx,
        median_performer_idx,
    ]

    # Recreate the data loader
    meta_test_iterator_new = meta_test_iterator_fn(batch_size=1)

    selected_samples = {idx: None for idx in selected_indices}
    remaining_indices = set(selected_indices)

    for batch in meta_test_iterator_new:
        # Choose by matching the sample target_vf
        for idx in list(remaining_indices):
            performer_row = df.loc[idx]

            if jnp.isclose(batch["id"], performer_row["id"]):
                sample = select_tree_index(batch, 0)
                selected_samples[idx] = sample
                remaining_indices.remove(idx)
            if not remaining_indices:
                break
        if not remaining_indices:
            break

    # if mma results are available, merge them with the meta-test results
    if cfg_eval.read_results:
        if mma_df is not None:
            key = "id"
            df = pd.merge(
                df.sort_values(key),
                mma_df.sort_values(key),
                on=key,
            )

    _partition = partial(eqx.partition, filter_spec=learner.context_filter)

    # Ensure the samples are in the correct order
    ordered_samples = [selected_samples[idx] for idx in selected_indices]

    # Stack the selected samples
    selected_batch = mtp.utils.tree_stack(ordered_samples)

    # Get a random batch for "gallery" plots
    random_batch = mtp.dataset.get_next(meta_test_iterator_fn(batch_size=16))

    # Common keywords
    common_kwds = {
        "tol": cfg_eval.convergence_tol,
        "steps": cfg_eval.meta_test_steps,
        "learner": learner,
        "batch": selected_batch,
        "min_steps": cfg_train.meta_learner.inner_steps,
        "threshold_loss_fn": threshold_loss_fn,
        "hparams": get_init_hparams(), 
    }

    # Partition the models
    params_meta, static_meta = _partition(learned_model)

    best_std_model = standard_models[best_init_idx]
    params_best_std, static_std_best = eqx.partition(
        best_std_model, learner.context_filter
    )

    # Perform adaptation for the best and worst performers
    (
        (adapted_state_meta, static),
        (_, losses_meta, _),
        (metrics_inner_meta, metrics_outer_meta),
    ) = adapt_until_convergence(
        params=params_meta, static=static_meta, **common_kwds
    )

    (
        (adapted_state_std_best, static),
        (_, losses_std_best, _),
        (metrics_inner_std_best, metrics_outer_std_best),
    ) = adapt_until_convergence(
        params=params_best_std,
        static=static_std_best,
        **common_kwds,
    )

    plot_gallery = cfg_eval.plot_gallery

    if plot_gallery:
        mtp.logger.info("Creating design gallery.")
        common_kwds = {
            "tol": cfg_eval.convergence_tol,
            "steps": cfg_eval.meta_test_steps,
            "learner": learner,
            "batch": random_batch,
            "threshold_loss_fn": threshold_loss_fn,
        }

        (
            (adapted_state_meta_random, static),
            (_, _),
            (_, _),
        ) = adapt_until_convergence(
            params=params_meta, static=static_meta, **common_kwds
        )

        (
            (adapted_state_std_random, static),
            (_, _),
            (_, _),
        ) = adapt_until_convergence(
            params=params_best_std,
            static=static_std_best,
            **common_kwds,
        )

    # ###########################################################################

    if plot_results:

        mtp.logger.info("Creating plots.")
        figure_path = Path(save_path) / cfg_eval.dataset.name / "figures"
        figure_path.mkdir(parents=True, exist_ok=True)

        plot_meta_losses(
            meta_losses, save_path=figure_path, save_name="meta_losses"
        )

        design_parameterisation = get_design_parameterisation(cfg_eval)

        # Generate designs for plotting
        @partial(jax.vmap, in_axes=(0, None, 0, 0))
        def multi_generate_design(params, static, hparams, sample):
            if cfg_train.strain_energy_input:
                e = sample["strain_energy"].reshape(-1, 1)
                input = jnp.concatenate([coords, e], axis=1)
            else:
                input = coords

            return design_parameterisation(
                input, sample, params, static, hparams
            )

        design_meta, _ = multi_generate_design(
            adapted_state_meta.params,
            static_meta,
            adapted_state_meta.hparams,
            selected_batch,
        )

        design_standard_best, _ = multi_generate_design(
            adapted_state_std_best.params,
            static_std_best,
            adapted_state_std_best.hparams,
            selected_batch,
        )

        if plot_gallery:
            designs_meta_random = multi_generate_design(
                adapted_state_meta_random.params,
                static_meta,
                adapted_state_meta_random.hparams,
                random_batch,
            )

            designs_std_random = multi_generate_design(
                adapted_state_std_random.params,
                static_std_best,
                random_batch,
            )

            plot_design_gallery(
                designs=designs_meta_random,
                test_batch=random_batch,
                save_path=figure_path,
                save_name=f"design_gallery_meta_{cfg_eval.meta_test_steps}_steps",
            )

            plot_design_gallery(
                designs=designs_std_random,
                test_batch=random_batch,
                save_path=figure_path,
                save_name=f"design_gallery_std_{cfg_eval.meta_test_steps}_steps",
            )

        plot_test_designs(
            designs_standard=design_standard_best,
            designs_meta=design_meta,
            metrics_standard_inner=metrics_inner_std_best,
            metrics_meta_inner=metrics_inner_meta,
            metrics_standard_outer=metrics_outer_std_best,
            metrics_meta_outer=metrics_outer_meta,
            steps_standard=adapted_state_std_best.step,
            steps_meta=adapted_state_meta.step,
            test_batch=selected_batch,
            labels=["Best", "Worst", "Typical"],
            save_path=figure_path,
            save_name=f"test_designs_{cfg_eval.meta_test_steps}_steps",
        )

        plot_performance_profiles(
            df,
            solver_names=["meta", "mma", f"{best_init_idx}"],
            plotted_metric="loss",
            save_path=figure_path,
            save_name=f"loss_perfprof_{cfg_eval.meta_test_steps}_test_steps",
        )

        plot_performance_profiles(
            df,
            solver_names=["meta", "mma", f"{best_init_idx}"],
            plotted_metric="steps",
            save_path=figure_path,
            save_name=f"steps_perfprof_{cfg_eval.meta_test_steps}_test_steps",
        )

        plot_performance_profiles(
            df,
            solver_names=["meta", "mma", f"{best_init_idx}"],
            plotted_metric="bw_loss",
            save_path=figure_path,
            save_name=f"thresholded_loss_perfprof_{cfg_eval.meta_test_steps}_test_steps",
        )

    return None
