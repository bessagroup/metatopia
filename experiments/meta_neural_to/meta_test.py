import time
from functools import partial
from os.path import join
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import numpy as np
import pandas as pd
from common import (
    adapt_until_convergence,
    AdaptationSummary,
    get_design_parameterisation,
    get_loss_fn,
    load_learned_model,
)
from hydra.utils import instantiate
from metatopia.dataset import get_next
from metatopia.dataset.to import get_iterator_fn
from metatopia.learners import get_filters

# import metatopia.learners as mtpl
from metatopia.solver import setup_solver_cvxopt
from metatopia.utils import get_grid_coords, tree_extend

# import optax
# from jaxtyping import PyTree
from omegaconf import DictConfig, OmegaConf


jax.config.update("jax_enable_x64", True)


###############################################################################
# Testing loop
###############################################################################
def run_meta_testing(
    model,
    meta_test_iterator_fn,
    inner_filter,
    inner_opt,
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
    params, static = eqx.partition(model, inner_filter)

    aggregated_results = None
    samples_processed = 0
    total_batches = (
        sample_size + batch_size - 1
    ) // batch_size  # ceiling division
    current_batch = 0

    while samples_processed < sample_size:
        batch = get_next(meta_test_iterator)
        current_batch += 1
        remaining = sample_size - samples_processed

        if remaining < batch_size:
            batch = jt.map(lambda x: x[:remaining], batch)

        adaptation_results = adapt_until_convergence(
            params,
            static,
            batch,
            loss_fn,
            thresholded_loss_fn,
            inner_opt,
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

        # Log every batch
        progress_percentage = (samples_processed / sample_size) * 100

        mtp.logger.info(
            f"Processed batch {current_batch}/{total_batches} "
            f"({progress_percentage:.1f}% complete, "
            f"{samples_processed}/{sample_size} samples)."
        )

    column_map = {
        "id": aggregated_results.id,
        "loss": aggregated_results.outer_losses,
        "loss_bw": aggregated_results.losses_bw,
        "steps": aggregated_results.steps,
        "compliance": aggregated_results.outer_metrics["compliance"],
        "volume": aggregated_results.outer_metrics["volume"],
    }

    df = pd.DataFrame(column_map)
    designs = aggregated_results.outer_metrics["design"]

    return df, designs


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg_test: DictConfig) -> None:
    # Load the training config
    cfg_train = OmegaConf.load(join(cfg_test.model_path, ".hydra/config.yaml"))

    # Load the dataset configuration
    current_file = Path(__file__).resolve()
    root_path = current_file.parents[2]
    data_path = root_path / "data" / "to"
    test_path = data_path / cfg_test.dataset.meta_test.name
    dataset_cfg = OmegaConf.load(
        data_path / f"{cfg_test.dataset.meta_test.name}.yaml"
    )

    # Topology optimization setup
    domain_shape = (dataset_cfg.Ny, dataset_cfg.Nx)
    coords = get_grid_coords(domain_shape)
    solver = setup_solver_cvxopt(**dataset_cfg)

    base_model_partial = instantiate(cfg_train.base_model)
    model_key = instantiate(cfg_train.model_key)

    # This is used to instantiate the learned model
    base_model = base_model_partial(key=model_key)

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

    inner_filter, outer_filter = get_filters(
        name=cfg_train.filter_name, model=base_model
    )

    # Load the meta_learner
    meta_learner_partial = instantiate(cfg_train.meta_learner)
    meta_learner = meta_learner_partial(
        base_model=base_model,
        outer_loss_fn=loss_fn,
        inner_loss_fn=loss_fn,
        inner_filter=inner_filter,
        outer_filter=outer_filter,
    )

    mtp.logger.info(f"Loading model weights from {cfg_test.model_path}")
    learned_model = load_learned_model(base_model, cfg_test.model_path)

    current_file = Path(__file__).resolve()

    meta_test_iterator_fn = get_iterator_fn(
        path=current_file.parent / test_path,
        seed=cfg_test.dataset.meta_test.seed,
    )

    mtp.logger.info(
        f"Testing the meta-learned model with {cfg_test.meta_test.steps} "
        "adaptation steps."
    )

    t0 = time.time()
    mtl_results, mtl_designs = run_meta_testing(
        learned_model,
        meta_test_iterator_fn,
        inner_filter,
        meta_learner.inner_opt,
        loss_fn,
        thresholded_loss_fn,
        **cfg_test.meta_test,
    )

    mtp.logger.info(f"Average loss (meta): {mtl_results['loss'].mean():.3f}")
    mtp.logger.info(f"Average steps (meta): {mtl_results['steps'].mean():.3f}")

    # Save the results to csv
    # [TODO Move this code outside of main (?)
    def save_results(df, save_path, filename):
        save_path = Path(save_path)
        results_path = (
            save_path
            / cfg_test.dataset.name
            / "results"
            / f"{cfg_test.meta_test.steps}_steps"
        )
        results_path.mkdir(parents=True, exist_ok=True)

        df.to_csv(
            results_path / filename,
            index=False,
        )
        mtp.logger.info(f"Results saved to {results_path}.")

    def save_designs(designs, ids, save_path, name):
        save_path = Path(save_path)
        designs_path = (
            save_path
            / cfg_test.dataset.name
            / "designs"
            / f"{cfg_test.meta_test.steps}_steps"
            / f"{name}"
        )
        designs_path.mkdir(parents=True, exist_ok=True)
        # Save the designs as numpy arrays with id as filename
        for design, id in zip(designs, ids):
            np.save(designs_path / f"{id}.npy", design)

        # Save csv (easier to check)
        for design, id in zip(designs, ids):
            np.savetxt(designs_path / f"{id}.csv", design, delimiter=",")

        mtp.logger.info(f"Designs saved to {designs_path}.")

    save_results(mtl_results, cfg_test.model_path, "meta_test.csv")
    save_designs(
        mtl_designs, mtl_results["id"], cfg_test.model_path, "meta_test"
    )

    if cfg_test.std_model.test:
        # Load the training config for standard NRTO
        cfg_std = OmegaConf.load(
            join(cfg_test.std_model.path, ".hydra/config.yaml")
        )
        model_key_std = instantiate(cfg_std.model_key)
        std_model_partial = instantiate(cfg_std.base_model)

        # Generate random keys for multiple initializations
        n_inits = cfg_test.std_model.n_inits
        keys = jr.split(model_key_std, n_inits)
        base_models = [std_model_partial(key=key) for key in keys]

        for i, base_model in enumerate(base_models):
            mtp.logger.info(
                f"Testing randomly initialized base model {i + 1}/{n_inits}."
            )
            inner_filter_std, _ = get_filters(
                name=cfg_std.filter_name, model=base_model
            )
            inner_opt_std = instantiate(cfg_std.meta_learner.inner_opt)

            # [NOTE]: We use a generic filter here
            std_results, std_designs = run_meta_testing(
                base_model,
                meta_test_iterator_fn,
                inner_filter_std,
                inner_opt_std,
                loss_fn,
                thresholded_loss_fn,
                **cfg_test.meta_test,
            )

            save_results(
                std_results,
                cfg_test.std_model.path,
                f"std_test_{i}.csv",
            )

            save_designs(
                std_designs,
                std_results["id"],
                cfg_test.model_path,
                f"std_test_{i}",
            )

            mtp.logger.info(
                f"Average loss (std_{i}): {std_results['loss'].mean():.3f}"
            )

            mtp.logger.info(
                f"Average steps (std_{i}): {std_results['steps'].mean():.3f}"
            )

        t1 = time.time()
        elapsed = t1 - t0

        mtp.logger.info(f"Testing completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
