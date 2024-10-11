import os
import time

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
import metatopia.learners as mtpl
import metatopia.utils as mtpu
import optax
from common import (
    get_loss_functions,
    get_meta_train_iterator_fns,
    run_meta_testing,
)
from metatopia.models import get_design_parameterisation
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


###############################################################################
# Traning loop
###############################################################################
def run_meta_training(learner, cfg):
    train_iterator_fn, validation_iterator_fn = get_meta_train_iterator_fns(
        cfg
    )

    # Placeholder for the initial hyperparameters
    learned_model, meta_losses, metrics = mtpl.learn(
        learner=learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=validation_iterator_fn,
    )

    return learner, learned_model, metrics, meta_losses


###############################################################################
# Model serialisation and loading
###############################################################################
def serialise(learner, init_model, learned_model, metrics, meta_losses):
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    mtp.logger.info(f"Saving trained models in {os.path.abspath(output_dir)}.")

    # 6a. Save the trained models
    eqx.tree_serialise_leaves(f"{output_dir}/init_model.eqx", init_model)

    eqx.tree_serialise_leaves(f"{output_dir}/learned_model.eqx", learned_model)

    # Save the meta-learner (for validation/ further training)
    eqx.tree_serialise_leaves(f"{output_dir}/learner.eqx", learner)

    # Save the training metricsmeta-learner (for validation/ further training)
    eqx.tree_serialise_leaves(f"{output_dir}/train_metrics.eqx", metrics)

    # Save the meta-losses as arrays - easier to load and plot
    with open(f"{output_dir}/meta_losses.npy", "wb") as f:
        jnp.save(f, meta_losses)


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="meta_train")
def main(cfg: DictConfig) -> None:
    # Set up the solver and define loss functions
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

    # Create a random key for use in the script
    key = jr.PRNGKey(cfg.seed)
    model_key, learner_key = jr.split(key)

    # Set up the design parameterisation
    model = mtp.models.get_model_by_name(cfg.base_model.name)(
        key=model_key, **cfg.base_model.hyperparameters
    )

    design_parameterisation = get_design_parameterisation(cfg)

    # Set up the optimisers and loss functions
    inner_loss, outer_loss = get_loss_functions(
        solver, coords, design_parameterisation, cfg.strain_energy_input
    )

    thresholded_loss_fn, _ = get_loss_functions(
        solver,
        coords,
        design_parameterisation,
        cfg.strain_energy_input,
        threshold=True,
    )
    scaled_loss_fn, _ = get_loss_functions(
        solver,
        coords,
        design_parameterisation,
        cfg.strain_energy_input,
        scale_by_volume=True,
    )

    inner_opt = optax.adam(cfg.meta_learner.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(cfg.meta_learner.outer_lr)

    base_learner = mtpl.get_learner_by_name(cfg.meta_learner.base_learner)
    context_filter, shared_filter = mtpl.get_filter_set_by_name(
        cfg.meta_learner.filter_set, model
    )

    learner = base_learner(
        model=model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
        context_filter=context_filter,
        shared_filter=shared_filter,
        cfg=cfg.meta_learner,
    )

    mtp.logger.info(
        f"Training {cfg.meta_learner.name} for "
        f"{cfg.meta_learner.outer_steps} outer steps, "
        f"{cfg.meta_learner.inner_steps} inner steps, "
        f"{cfg.meta_learner.batch_size} task(s) per batch."
    )

    t0 = time.time()

    learner, learned_model, metrics, meta_losses = run_meta_training(
        learner, cfg
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Save the results
    serialise(
        learner=learner,
        init_model=model,
        learned_model=learned_model,
        metrics=metrics,
        meta_losses=meta_losses,
    )

    # Run the meta-testing
    t0 = time.time()

    run_meta_testing(
        learner=learner,
        learned_model=learned_model,
        meta_losses=meta_losses,
        cfg_eval=cfg,
        cfg_train=cfg,
        coords=coords,
        plot_results=cfg.plot_results,
        thresholded_loss_fn=thresholded_loss_fn,
        scaled_loss_fn=scaled_loss_fn,
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Meta-testing completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
