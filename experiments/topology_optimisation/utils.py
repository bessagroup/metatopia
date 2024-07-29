"""
Common functions used for running topology optimisation experiments.
"""

import os
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import numpy as np
import optimistix
import pandas as pd
from jaxtyping import PyTree
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,
    xu_heaviside_filter,
)
from metatopia.utils import (
    append_final_results,
    plot_compliance_comparison,
    plot_meta_losses,
    plot_test_designs,
)
from optimistix._misc import cauchy_termination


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
    solver: Any, coords: jax.Array, strain_energy_input: bool = False
) -> Tuple[Callable, Callable]:

    def inner_loss(params: PyTree, static, sample):
        design_model = eqx.combine(params, static)

        if strain_energy_input:
            e = sample["strain_energy"].reshape(-1, 1)
            input = jnp.concatenate([coords, e], axis=1)
        else:
            input = coords

        rho = design_model(input, sample)
        compliance = solver(rho, sample)

        loss = compliance / sample["reference_compliance"]
        volume = jnp.mean(rho)

        results = TopOptResult(compliance=compliance, volume=volume)

        return loss, results

    outer_loss = inner_loss

    return inner_loss, outer_loss


###############################################################################
# Design model definition
###############################################################################
def get_design_model(
    cfg_train,
    domain_shape: Tuple[int, int],
    *,
    key: jr.PRNGKey,
):

    base_model = mtp.models.get_model_by_name(cfg_train.base_model.name)(
        key=key, **cfg_train.base_model.hyperparameters
    )

    filters = [
        get_cone_filter(domain_shape, r_min=cfg_train.top_opt.r_min),
        get_hoyer_filter(),
    ]

    design_model = mtp.models.DesignModel(
        base_model=base_model,
        domain_shape=domain_shape,
        filters=filters,
        boost_factor=10.0,
    )

    return design_model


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


def adapt_until_convergence(
    learner, params: PyTree, static: PyTree, batch: Any, steps: int, tol: float
) -> Tuple[PyTree, jax.Array, PyTree]:

    def _adapt_until_convergence(
        params: PyTree, static: PyTree, sample: Any, max_steps: int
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

        def terminate_fn(loss, loss_prev, params, params_prev):
            """
            Termination condition. For now, just checks if the loss
            has stabilised.
            """
            terminate = cauchy_termination(
                atol=tol,
                rtol=tol,
                norm=optimistix.max_norm,
                y=loss,
                y_diff=(loss - loss_prev),
                f=params,
                f_diff=jt.map(jnp.subtract, params, params_prev),
            )

            return terminate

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
            terminate = terminate_fn(
                loss, loss_prev, state.params, state_prev.params
            )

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
        model_std = get_design_model(
            cfg_train,
            domain_shape=(cfg_train.top_opt.Ny, cfg_train.top_opt.Nx),
            key=keys[i],
        )

        params_std, _ = eqx.partition(model_std, learner.shared_filter)
        params_std_list.append(params_std)

    return params_std_list


def log_meta_testing_info(cfg_eval, cfg_train, meta_test_size):
    msg = f"Meta-testing on {meta_test_size} tasks for {cfg_eval.meta_test_steps} inner steps."
    if cfg_train:
        msg += f" Original training used {cfg_train.meta_learner.inner_steps} inner steps."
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
        "batch_id": [],
        "sample_id": [],
    }

    for i in range(n_inits):
        results[f"steps_std_{i}"] = []
        results[f"loss_std_{i}"] = []
        results[f"compliance_std_{i}"] = []

    return results


def process_meta_test_batch(
    batch_id: int,
    meta_test_batch_size: int,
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
        params=params_meta, static=static, **common_kwds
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
            **common_kwds,
        )

        flatten_and_extend(results, f"steps_std_{idx}", adapted_state_std.step)
        flatten_and_extend(results, f"loss_std_{idx}", losses_std)
        flatten_and_extend(
            results, f"compliance_std_{idx}", metrics_std_outer.compliance
        )

    flatten_and_extend(results, "sample_id", np.arange(meta_test_batch_size))
    flatten_and_extend(results, "batch_id", [batch_id] * meta_test_batch_size)
    flatten_and_extend(results, "target_vf", metrics_outer_meta.volume)

    return results


def run_meta_testing(
    learner,
    learned_model,
    meta_losses,
    cfg_eval,
    coords: jax.Array,
    plot_results: bool = True,
    strain_energy_input: bool = False,
    cfg_train=None,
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
    params_meta, static = eqx.partition(
        learned_model, learner.shared_filter
    )

    n_inits = cfg_eval.n_inits

    # Create n_inits randomly initialised standard models
    params_std_list = initalise_standard_models(n_inits, cfg_train, learner)

    log_meta_testing_info(cfg_eval, cfg_train, meta_test_size)

    # Perform meta-testing in a sequential manner
    n_batches = max(meta_test_size // meta_test_batch_size, 1)

    warn_if_not_divisible(meta_test_size, meta_test_batch_size)

    results = initialise_results_dict(n_inits)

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
            "batch": meta_test_batch,
        }

        results = process_meta_test_batch(
            batch_id,
            meta_test_batch_size,
            params_meta,
            params_std_list,
            static,
            results,
            common_kwds,
        )

    # Convert the dict to DataFrames
    results = pd.DataFrame(results)

    print(results)

    # # mtp.logger.info(
    # #     f"{'Test loss (regular):':<30}{results['loss_std'].mean():.4f}"
    # # )
    # # mtp.logger.info(
    # #     f"{'Test loss (meta):':<30}{results['loss_meta'].mean():.4f}"
    # # )

    # # mtp.logger.info(
    # #     f"{'Test steps (regular):':<30}{results['steps_std'].mean()}"
    # # )
    # # mtp.logger.info(
    # #     f"{'Test steps (meta):':<30}{results['steps_meta'].mean()}"
    # # )

    # # Now, we need a mechanism for choosing which designs to plot
    # # Ideally, we should show cases where the meta-learner has best performance
    # # worst performance and median performance

    # # Calculate difference between meta and best initialisation
    # # First, take the mean of all columns including "loss_std"

    # loss_std_means = results[[f"loss_std_{i}" for i in range(n_inits)]].mean()
    # best_init_idx = loss_std_means.idxmin()

    # print(f"Best initialisation idx: {best_init_idx}")

    # best_init_key = best_init_idx
    # best_init_idx_number = int(best_init_idx.split("_")[-1])

    # df = results
    # df["loss_improvement"] = (
    #     100 * (df[best_init_key] - df["loss_meta"]) / df[best_init_key]
    # )

    # # Find indices of best, worst, and median performers
    # best_performer_idx = df["loss_improvement"].idxmax()
    # worst_performer_idx = df["loss_improvement"].idxmin()

    # median_index = len(df) // 2
    # median_performer_idx = (
    #     df["loss_improvement"].nsmallest(median_index + 1).idxmax()
    # )

    # # This pertains to samples where performance is best
    # best_performer = df.loc[best_performer_idx]
    # worst_performer = df.loc[worst_performer_idx]
    # median_performer = df.loc[median_performer_idx]

    # # Recreate the data loader
    # meta_test_iterator_new = meta_test_iterator_fn(
    #     batch_size=meta_test_batch_size
    # )

    # for selected_batch_id, selected_batch in enumerate(meta_test_iterator_new):
    #     if selected_batch_id == best_performer["batch_id"]:
    #         break

    # def select_tree_index(tree, idx):
    #     idx = int(idx)
    #     return jt.map(lambda x: jnp.expand_dims(x[idx], axis=0), tree)

    # best_sample = select_tree_index(
    #     selected_batch, best_performer["sample_id"]
    # )

    # # Common keywords
    # common_kwds = {
    #     "tol": cfg_eval.convergence_tol,
    #     "steps": cfg_eval.meta_test_steps,
    #     "learner": learner,
    #     "batch": best_sample,
    # }

    # (
    #     (adapted_state_meta_best, static_meta_best),
    #     (_, losses_meta),
    #     (metrics_inner_meta_best, metrics_outer_meta_best),
    # ) = adapt_until_convergence(
    #     params=params_meta, static=static_meta, **common_kwds
    # )

    # (
    #     (adapted_state_std_best, static_std_best),
    #     (_, losses_meta),
    #     (metrics_inner_meta_best, metrics_outer_meta_best),
    # ) = adapt_until_convergence(
    #     params=models_std["params"][best_init_idx_number],
    #     static=models_std["static"][best_init_idx_number],
    #     **common_kwds,
    # )

    # ###########################################################################

    # if plot_results:
    #     save_path = Path(cfg_eval.load_checkpoint) / "figures"
    #     save_path.mkdir(parents=True, exist_ok=True)

    #     # plot_meta_losses(
    #     #     meta_losses, save_path=save_path, save_name="meta_losses"
    #     # )

    #     # Generate designs for plotting
    #     @partial(jax.vmap, in_axes=(0, None, 0))
    #     def multi_generate_design(params, static, sample):
    #         model = eqx.combine(params, static)
    #         if strain_energy_input:
    #             e = sample["strain_energy"].reshape(-1, 1)
    #             input = jnp.concatenate([coords, e], axis=1)
    #         else:
    #             input = coords

    #         return model(input, sample)

    #     design_meta_best = multi_generate_design(
    #         adapted_state_meta_best.params,
    #         static_meta_best,
    #         best_sample,
    #     )

    #     # TO DO - add the best performer to the plot
    #     design_standard = multi_generate_design(
    #         adapted_state_std_best.params,
    #         static_std_best,
    #         best_sample,
    #     )

    #     n_plots = min(4, meta_test_batch_size)

    #     plot_test_designs(
    #         design_standard,
    #         design_meta_best,
    #         None,
    #         None,
    #         best_sample,
    #         n_plots=1,
    #         save_path=save_path,
    #         save_name=f"test_designs_{cfg_eval.meta_test_steps}_seed_{cfg_eval.dataset.meta_test_seed}",
    #     )

    #     # plot_compliance_comparison(
    #     #     metrics_meta_inner,
    #     #     metrics_std_inner,
    #     #     steps_meta,
    #     #     steps_std,
    #     #     n_plots,
    #     #     save_path=save_path,
    #     #     save_name=f"adaptation_{cfg_eval.meta_test_steps}_seed_{cfg_eval.dataset.meta_test_seed}",
    #     # )

    return None
