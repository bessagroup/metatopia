import os  # noqa: I001
import time
from os.path import join

import equinox as eqx
import hydra
from hydra.utils import instantiate
import jax
import jax.tree as jt

# import jax.numpy as jnp
# import jax.random as jr
import metatopia as mtp
from metatopia.utils import tree_extend

# import metatopia.learners as mtpl
from metatopia.solver import setup_solver_cvxopt
from metatopia.utils import get_grid_coords
from metatopia.learners import get_filters
from metatopia.dataset import get_next

# import optax
# from jaxtyping import PyTree
from omegaconf import DictConfig, OmegaConf

# from common import get_loss_functions, run_meta_testing, load_model

from common import get_design_parameterisation, get_loss_fn, load_learned_model
from functools import partial
from common import adapt_until_convergence, AdaptationSummary


jax.config.update("jax_enable_x64", True)


###############################################################################
# Testing loop
###############################################################################
def run_meta_testing(
    model,
    meta_test_iterator_fn,
    task_filter,
    task_opt,
    loss_fn,
    thresholded_loss_fn,
    *,
    sample_size,
    batch_size,
    steps,
    min_steps,
    tol,
):
    """Tests a single model at a time."""
    meta_test_iterator = meta_test_iterator_fn(batch_size=batch_size)

    sample_size = sample_size or len(meta_test_iterator) * batch_size
    params, static = eqx.partition(model, task_filter)

    aggregated_results = None
    samples_processed = 0

    while samples_processed < sample_size:
        batch = get_next(meta_test_iterator)
        remaining = sample_size - samples_processed

        if remaining < batch_size:
            batch = jt.map(lambda x: x[:remaining], batch)

        adaptation_results = adapt_until_convergence(
            params,
            static,
            batch,
            loss_fn,
            thresholded_loss_fn,
            task_opt,
            steps=steps,
            min_steps=min_steps,
            tol=tol,
        )

        summary_results = AdaptationSummary(
            outer_losses=adaptation_results.outer_losses,
            outer_metrics=adaptation_results.outer_metrics,
            losses_bw=adaptation_results.losses_bw,
            steps=adaptation_results.steps,
            id=adaptation_results.id,
        )

        # Only accumulate the most important results

        if aggregated_results is None:
            aggregated_results = summary_results
        else:
            aggregated_results = tree_extend(
                aggregated_results, summary_results, expand_dims=False
            )
        samples_processed += min(remaining, batch_size)


    # Convert to a dataframe - each leaft is a 1D array which can 
    # be flattened to a single row - the names should be specified 
    # with some dict


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg_test: DictConfig) -> None:
    # Load the training config
    cfg_train = OmegaConf.load(join(cfg_test.model_path, ".hydra/config.yaml"))

    # Topology optimization setup
    domain_shape = (cfg_test.top_opt.Ny, cfg_test.top_opt.Nx)
    coords = get_grid_coords(domain_shape)
    solver = setup_solver_cvxopt(cfg_test.top_opt)

    base_model = instantiate(cfg_train.base_model)

    design_parameterisation = get_design_parameterisation(
        domain_shape, cfg_test.top_opt.filter_radius
    )

    _get_loss_fn = partial(
        get_loss_fn,
        solver,
        coords,
        design_parameterisation,
        condition_on_strain_energy=(cfg_train.base_model.in_features == 3),
    )
    loss_fn = _get_loss_fn(kind="standard")
    thresholded_loss_fn = _get_loss_fn(kind="thresholded")

    task_filter, meta_filter = get_filters(
        name=cfg_train.filter_name, model=base_model
    )

    # Load the meta_learner
    meta_learner_partial = instantiate(cfg_train.meta_learner)
    meta_learner = meta_learner_partial(
        base_model=base_model,
        meta_loss_fn=loss_fn,
        task_loss_fn=loss_fn,
        task_filter=task_filter,
        meta_filter=meta_filter,
    )

    mtp.logger.info("Loading the meta-learned model.")
    learned_model = load_learned_model(base_model, cfg_test.model_path)

    meta_test_iterator_fn = instantiate(cfg_test.dataset)

    run_meta_testing(
        learned_model,
        meta_test_iterator_fn,
        task_filter,
        meta_learner.task_opt,
        loss_fn,
        thresholded_loss_fn,
        **cfg_test.meta_test,
    )
    # t1 = time.time()
    # elapsed = t1 - t0
    # mtp.logger.info(f"Meta-testing completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
