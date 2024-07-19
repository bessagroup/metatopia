"""
Common functions used for running topology optimisation experiments.
"""

import os
from functools import partial
from typing import Any, Callable, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
from jaxtyping import PyTree
from metatopia.filters import get_cone_filter, get_hoyer_filter
from metatopia.utils import (
    plot_compliance_comparison,
    plot_meta_losses,
    plot_test_designs,
    tree_l2_norm,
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

        reg = tree_l2_norm(params, squared=True)
        lam = 1e-3

        loss = loss + lam * reg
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
        boost_factor=5.0,
    )

    return design_model


###############################################################################
# Data iterators
###############################################################################
def get_iterator_fn(path, seed):
    return mtp.dataset.get_iterator_fn(os.path.join(absolute_path, path), seed)


def get_meta_train_iterator_fns(cfg) -> Tuple[Callable, Callable]:

    # Note that the datasets are shuffled using the same seed
    train_iterator_fn = get_iterator_fn(
        cfg.dataset.train_path, cfg.dataset.meta_train_seed
    )
    validation_iterator_fn = get_iterator_fn(
        cfg.dataset.validation_path, cfg.dataset.meta_train_seed
    )

    return train_iterator_fn, validation_iterator_fn


def get_meta_test_iterator(cfg) -> Callable:
    test_iterator_fn = get_iterator_fn(
        cfg.dataset.test_path, cfg.dataset.meta_test_seed
    )
    return test_iterator_fn


###############################################################################
# Meta-testing
###############################################################################
def run_meta_testing(
    learner,
    init_model,
    learned_model,
    meta_losses,
    cfg,
    coords: jax.Array,
    plot_results: bool = True,
    strain_energy_input: bool = False,
    cfg_train=None,
):
    meta_test_batch_size = cfg.meta_test_batch_size

    meta_test_iterator = get_meta_test_iterator(cfg)
    meta_test_batch = next(meta_test_iterator(batch_size=meta_test_batch_size))

    params, static = eqx.partition(learned_model, learner.shared_filter)
    params_init, static_init = eqx.partition(init_model, learner.shared_filter)

    msg = (
        f"Meta-testing on {meta_test_batch_size} tasks for "
        f"{cfg.meta_test_steps} inner steps."
    )

    if cfg_train is not None:
        msg += (
            f" Original training used {cfg_train.meta_learner.inner_steps} "
            "inner steps."
        )

    mtp.logger.info(msg)
    (
        (adapted_params, adapted_static),
        (_, losses_meta),
        (metrics_meta_inner, metrics_meta_outer),
    ) = learner.adapt_and_evaluate(
        params,
        static,
        meta_test_batch,
        meta_test_batch,
        cfg.meta_test_steps,
    )

    (
        (adapted_params_init, adapted_static_init),
        (_, losses_std),
        (metrics_std_inner, metrics_std_outer),
    ) = learner.adapt_and_evaluate(
        params_init,
        static_init,
        meta_test_batch,
        meta_test_batch,
        cfg.meta_test_steps,
    )

    mean_std_loss = jnp.mean(losses_std)
    mean_meta_loss = jnp.mean(losses_meta)

    mtp.logger.info(f"{'Test loss (standard):':<30}{mean_std_loss:.4f}")
    mtp.logger.info(f"{'Test loss (meta):':<30}{mean_meta_loss:.4f}")

    n_plots = min(meta_test_batch_size, 3)

    if plot_results:
        plot_meta_losses(meta_losses)

        # Improvement measure: positive values indicates improvements
        improvement = (losses_std - losses_meta) / losses_std

        # Get indices for best, worst, and median improvements
        # first element will have the smallest improvement
        sorted_indices = jnp.argsort(improvement)

        # By default in ascending order - worst has smallest improvement
        worst_index = sorted_indices[0]
        best_index = sorted_indices[-1]
        median_index = sorted_indices[meta_test_batch_size // 2]

        # Generate designs for plotting
        @partial(jax.vmap, in_axes=(0, None, 0))
        def multi_generate_design(params, static, sample):
            model = eqx.combine(params, static)
            if strain_energy_input:
                e = sample["strain_energy"].reshape(-1, 1)
                input = jnp.concatenate([coords, e], axis=1)
            else:
                input = coords

            return model(input, sample)

        selected_indices = jnp.array([best_index, median_index, worst_index])

        def select_indices(tree, indices):
            return jax.tree_map(lambda x: jnp.take(x, indices, axis=0), tree)

        selected_meta_test_batch = select_indices(
            meta_test_batch, selected_indices
        )

        selected_adapted_params = select_indices(
            adapted_params, selected_indices
        )

        selected_adapted_params_init = select_indices(
            adapted_params_init, selected_indices
        )

        designs_meta = multi_generate_design(
            selected_adapted_params,
            adapted_static,
            selected_meta_test_batch,
        )
        designs_standard = multi_generate_design(
            selected_adapted_params_init,
            adapted_static_init,
            selected_meta_test_batch,
        )

        selected_metrics_std_outer = select_indices(
            metrics_std_outer, selected_indices
        )
        selected_metrics_meta_outer = select_indices(
            metrics_meta_outer, selected_indices
        )

        plot_test_designs(
            designs_standard,
            designs_meta,
            selected_metrics_std_outer,
            selected_metrics_meta_outer,
            selected_meta_test_batch,
            labels=["Best", "Median", "Worst"],
            save_path=cfg.load_checkpoint,
            save_name=f"test_designs_{cfg.meta_test_steps}_seed_{cfg.dataset.meta_test_seed}",
        )

        # [NOTE]: It would be more efficient to generate n_plots designs
        # designs_meta = multi_generate_design(
        #     adapted_params, adapted_static, meta_test_batch
        # )
        # designs_standard = multi_generate_design(
        #     adapted_params_init, adapted_static_init, meta_test_batch
        # )

        # plot_test_designs(
        #     designs_standard,
        #     designs_meta,
        #     metrics_std_outer,
        #     metrics_meta_outer,
        #     meta_test_batch,
        #     n_plots=n_plots,
        #     save_path=cfg.load_checkpoint,
        #     save_name=f"test_designs_{cfg.meta_test_steps}_seed_{cfg.dataset.meta_test_seed}",
        # )

        # plot_compliance_comparison(
        #     metrics_meta_inner, metrics_std_inner, n_plots
        # )

    return None
