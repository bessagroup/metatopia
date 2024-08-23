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
from metatopia.models import get_design_parameterisation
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
def get_loss_functions(
    solver: Any,
    coords: jax.Array,
    design_parameterisation: Callable,
    strain_energy_input: bool,
) -> Tuple[Callable, Callable]:

    def inner_loss(params: PyTree, static: PyTree, sample: PyTree):

        if strain_energy_input:
            e = sample["strain_energy"].reshape(-1, 1)
            input = jnp.concatenate([coords, e], axis=1)
        else:
            input = coords

        rho = design_parameterisation(input, sample, params, static)

        # Solve FE for compliance
        compliance = solver(rho, sample)
        loss = compliance / sample["reference_compliance"]
        volume = jnp.mean(rho)

        results = TopOptResult(compliance=compliance, volume=volume)

        return loss, results

    outer_loss = inner_loss

    return inner_loss, outer_loss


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
    opt_state: PyTree
    step: int


@eqx.filter_jit
def adapt_until_convergence(
    learner,
    params: PyTree,
    static: PyTree,
    batch: Any,
    steps: int,
    tol: float,
) -> Tuple[PyTree, jax.Array, PyTree]:

    def _adapt_until_convergence(
        params: PyTree,
        static: PyTree,
        sample: Any,
        max_steps: int,
    ):
        """
        Single task adaptation until convergence
        """

        def step(state: _OptState):
            """Single inner loop step"""
            (loss, metrics), grads = jax.value_and_grad(
                learner.inner_loss_fn, has_aux=True
            )(state.params, static, sample)

            updates, opt_state = learner.inner_opt.update(
                grads, state.opt_state
            )
            params = eqx.apply_updates(state.params, updates)

            new_state = _OptState(
                params=params,
                opt_state=opt_state,
                step=state.step + 1,
            )

            return new_state, loss, metrics

        def terminate_fn(loss, loss_prev):
            """
            Termination condition. For now, just checks if the loss
            has stabilised.
            """
            # Terminate if the loss has stabilised
            scale = tol * (1 + jnp.abs(loss))
            return jnp.abs(loss - loss_prev) / scale < 1.0

        def scan_fn(carry, _):
            state_prev, loss_prev, metrics, terminate = carry

            # Do a step
            def no_op(state_prev):
                return state_prev, loss_prev, metrics

            # Only do a step if we haven't terminated yet
            state, loss, metrics = jax.lax.cond(
                terminate, no_op, step, state_prev
            )

            # Check if we should terminate
            terminate = terminate_fn(loss, loss_prev)

            return (state, loss, metrics, terminate), (loss, metrics)

        opt_state = learner.inner_opt.init(params)
        init_state = _OptState(params=params, opt_state=opt_state, step=0)

        init_metrics = TopOptResult(compliance=0.0, volume=0.0)

        (adapted_state, _, _, _), (inner_losses, metrics) = eqxi.scan(
            scan_fn,
            (init_state, 0.0, init_metrics, False),
            jnp.arange(max_steps),
            kind="lax",
        )

        final_loss, final_metrics = learner.inner_loss_fn(
            adapted_state.params, static, sample
        )

        # Calculate the final loss and metrics.
        inner_losses = append_final_results(inner_losses, final_loss)
        inner_metrics = append_final_results(metrics, final_metrics)

        # There is no need to run a separate evaluation step, as the final
        # loss and metrics are already calculated in the inner loop.

        return (
            adapted_state,
            (inner_losses, final_loss),
            (inner_metrics, final_metrics),
        )

    (
        adapted_state,
        (inner_losses, outer_losses),
        (inner_metrics, outer_metrics),
    ) = eqx.filter_vmap(
        _adapt_until_convergence, in_axes=(None, None, 0, None)
    )(
        params, static, batch, steps
    )

    return (
        (adapted_state, static),
        (inner_losses, outer_losses),
        (inner_metrics, outer_metrics),
    )


def flatten_and_extend(results_dict, key, values):
    results_dict[key].extend(np.array(values).flatten())


def initalise_standard_models(n_inits, cfg_train, learner):
    """
    Returns a dictionary of random model initialisations
    """
    keys = jr.split(jr.PRNGKey(5), n_inits)
    params_std_list = []

    for i in range(n_inits):
        model_std = mtp.models.get_model_by_name(cfg_train.base_model.name)(
            key=keys[i], **cfg_train.base_model.hyperparameters
        )

        params_std, _ = eqx.partition(model_std, learner.shared_filter)
        params_std_list.append(params_std)

    return params_std_list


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


def initialise_results_dict(n_inits):
    results = {
        "steps_meta": [],
        "loss_meta": [],
        "compliance_meta": [],
        "target_vf": [],
        "id": [],
    }

    for i in range(n_inits):
        results[f"steps_std_{i}"] = []
        results[f"loss_std_{i}"] = []
        results[f"compliance_std_{i}"] = []

    return results


def process_meta_test_batch(
    batch: PyTree,
    params_meta: PyTree,
    params_std_list: List[PyTree],
    static: PyTree,
    results: Dict[str, List],
    common_kwds,
):

    # Adaptation for meta-learned model
    (
        (adapted_state_meta, static),
        (_, losses_meta),
        (metrics_inner_meta, metrics_outer_meta),
    ) = adapt_until_convergence(
        params=params_meta, static=static, batch=batch, **common_kwds
    )

    # Accumulate results in the dictionary
    flatten_and_extend(results, "steps_meta", adapted_state_meta.step)
    flatten_and_extend(results, "loss_meta", losses_meta)
    flatten_and_extend(
        results, "compliance_meta", metrics_outer_meta.compliance
    )

    # Adaptation for standard models (multiple initialisations)

    for idx, params_std in enumerate(params_std_list):
        (
            (adapted_state_std, _),
            (_, losses_std),
            (metrics_std_inner, metrics_std_outer),
        ) = adapt_until_convergence(
            params=params_std,
            static=static,
            batch=batch,
            **common_kwds,
        )

        flatten_and_extend(results, f"steps_std_{idx}", adapted_state_std.step)
        flatten_and_extend(results, f"loss_std_{idx}", losses_std)
        flatten_and_extend(
            results, f"compliance_std_{idx}", metrics_std_outer.compliance
        )

    flatten_and_extend(results, "id", batch["id"])
    flatten_and_extend(results, "target_vf", metrics_outer_meta.volume)

    return results


def select_tree_index(tree, idx):
    idx = int(idx)
    return jt.map(lambda x: x[idx], tree)


def run_meta_testing(
    learner,
    learned_model,
    meta_losses,
    cfg_eval,
    cfg_train,
    coords: jax.Array,
    cfg_init=None,  # used when tested init is different from the learned model
    plot_results: bool = True,
):
    """
    This function is used both to run meta-testing after training and
    separately, e.g. to evaluate the performance of a pre-trained model
    on a new dataset. The process is sequential in nature to prevent
    OOM errors.
    """

    meta_test_batch_size = cfg_eval.meta_test_batch_size
    meta_test_iterator_fn = get_meta_test_iterator(cfg_eval)
    meta_test_iterator = meta_test_iterator_fn(batch_size=meta_test_batch_size)

    meta_test_size = (
        cfg_eval.meta_test_size
        or len(meta_test_iterator) * meta_test_batch_size
    )

    # Load the learned model
    params_meta, static = eqx.partition(learned_model, learner.shared_filter)

    # Create n_inits randomly initialised standard models
    n_inits = cfg_eval.n_inits

    params_std_list = initalise_standard_models(
        n_inits, cfg_init if cfg_init else cfg_train, learner
    )

    log_meta_testing_info(cfg_eval, cfg_train, meta_test_size)

    # Perform meta-testing in a sequential manner
    n_batches = max(meta_test_size // meta_test_batch_size, 1)

    warn_if_not_divisible(meta_test_size, meta_test_batch_size)

    results = initialise_results_dict(n_inits)

    save_path = (
        cfg_eval.load_checkpoint
        if cfg_eval.load_checkpoint
        else hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    )

    # Save the results to csv
    results_path = Path(save_path) / cfg_eval.dataset.name / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    if cfg_eval.read_results:
        # Read the results from the csv
        df = pd.read_csv(
            results_path
            / f"meta_test_{cfg_eval.meta_test_steps}_{n_inits}_seeds.csv"
        )

        try:
            mma_df = pd.read_csv(
                results_path / f"mma_test_{cfg_eval.meta_test_steps}.csv"
            )

            mma_meta_df = pd.read_csv(
                results_path / f"mma_meta_test_{cfg_eval.meta_test_steps}.csv"
            )

        except FileNotFoundError:
            mma_df = None
            mma_meta_df = None

    else:
        # Alternatively, run the meta-testing

        # STEP 1. Iterate over the whole meta-test set, adapt until convergence
        # and note the results for each task - this only needs to be done once

        # Iterate over the whole meta-test set
        for batch_id in range(n_batches):
            meta_test_batch = mtp.dataset.get_next(meta_test_iterator)
            mtp.logger.info(
                f"Processing meta-test batch {batch_id + 1}/{n_batches}"
            )

            # Common keywords
            common_kwds = {
                "tol": cfg_eval.convergence_tol,
                "steps": cfg_eval.meta_test_steps,
                "learner": learner,
            }

            results = process_meta_test_batch(
                meta_test_batch,
                params_meta,
                params_std_list,
                static,
                results,
                common_kwds,
            )

        # Convert the results to a DataFrame and save
        df = pd.DataFrame(results)

    loss_std_means = df[[f"loss_std_{i}" for i in range(n_inits)]].mean()
    best_init_key = loss_std_means.idxmin()
    best_init_idx = int(best_init_key.split("_")[-1])

    mtp.logger.info(f"Test loss (meta): {df['loss_meta'].mean():.4f}")
    mtp.logger.info(
        f"Test loss (standard, best of {n_inits}): {df[best_init_key].mean():.4f}"
    )

    mtp.logger.info("Post-processing the results.")

    if not cfg_eval.read_results:
        # Add a column with improvement
        df["improvement"] = (
            100 * (df[best_init_key] - df["loss_meta"]) / df[best_init_key]
        )

    # Post-processing of the results
    # Find indices of best, worst, and median performers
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
            df = pd.merge_asof(
                df.sort_values(key),
                mma_df.sort_values(key),
                direction="nearest",
                on=key,
            )

        if mma_meta_df is not None:
            key = "id"
            df = pd.merge_asof(
                df.sort_values(key),
                mma_meta_df.sort_values(key),
                direction="nearest",
                on=key,
            )

    # Ensure the samples are in the correct order
    ordered_samples = [selected_samples[idx] for idx in selected_indices]

    # Stack the selected samples
    selected_batch = mtp.utils.tree_stack(ordered_samples)

    # Get a random batch for "gallery" plots
    random_batch = mtp.dataset.get_next(meta_test_iterator_fn(batch_size=16))

    if not cfg_eval.read_results:
        df.to_csv(
            results_path
            / f"meta_test_{cfg_eval.meta_test_steps}_{n_inits}_seeds.csv",
            index=False,
        )

    # Common keywords
    common_kwds = {
        "tol": cfg_eval.convergence_tol,
        "steps": cfg_eval.meta_test_steps,
        "learner": learner,
        "batch": selected_batch,
    }

    (
        (adapted_state_meta, static),
        (_, losses_meta),
        (metrics_inner_meta, metrics_outer_meta),
    ) = adapt_until_convergence(
        params=params_meta, static=static, **common_kwds
    )

    (
        (adapted_state_std_best, static),
        (_, losses_std_best),
        (metrics_inner_std_best, metrics_outer_std_best),
    ) = adapt_until_convergence(
        params=params_std_list[best_init_idx],
        static=static,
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
        }

        (
            (adapted_state_meta_random, static),
            (_, _),
            (_, _),
        ) = adapt_until_convergence(
            params=params_meta, static=static, **common_kwds
        )

        (
            (adapted_state_std_random, static),
            (_, _),
            (_, _),
        ) = adapt_until_convergence(
            params=params_std_list[best_init_idx],
            static=static,
            **common_kwds,
        )

    # ###########################################################################

    if plot_results:
        figure_path = Path(save_path) / cfg_eval.dataset.name / "figures"
        figure_path.mkdir(parents=True, exist_ok=True)

        plot_meta_losses(
            meta_losses, save_path=figure_path, save_name="meta_losses"
        )

        design_parameterisation = get_design_parameterisation(cfg_eval)

        # Generate designs for plotting
        @partial(jax.vmap, in_axes=(0, None, 0))
        def multi_generate_design(params, static, sample):
            if cfg_train.strain_energy_input:
                e = sample["strain_energy"].reshape(-1, 1)
                input = jnp.concatenate([coords, e], axis=1)
            else:
                input = coords

            return design_parameterisation(input, sample, params, static)

        design_meta = multi_generate_design(
            adapted_state_meta.params,
            static,
            selected_batch,
        )

        design_standard_best = multi_generate_design(
            adapted_state_std_best.params,
            static,
            selected_batch,
        )

        if plot_gallery:
            designs_meta_random = multi_generate_design(
                adapted_state_meta_random.params,
                static,
                random_batch,
            )

            designs_std_random = multi_generate_design(
                adapted_state_std_random.params,
                static,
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

    return None
