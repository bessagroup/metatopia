import functools as ft
import os
import time
from os.path import join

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
from omegaconf import DictConfig, OmegaConf


jax.config.update("jax_enable_x64", True)


###############################################################################
# Traning loop
###############################################################################
def run_meta_training(
    meta_learner,
    *,
    train_path,
    validation_path,
    seed,
    batch_size,
    task_steps,
    meta_steps,
    log_every_n=None,
):
    train_iterator_fn, validation_iterator_fn = get_meta_train_iterator_fns(
        train_path, validation_path, seed
    )

    # Placeholder for the initial hyperparameters
    meta_learned_model, meta_losses, metrics = mtpl.meta_learn(
        meta_learner=meta_learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=validation_iterator_fn,
        batch_size=batch_size,
        meta_steps=meta_steps,
        task_steps=task_steps,
        log_every_n=log_every_n,
    )

    return meta_learner, meta_learned_model, metrics, meta_losses


###############################################################################
# Model serialisation and loading
###############################################################################
def serialise(
    meta_learner, base_model, meta_learned_model, metrics, meta_losses
):
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    mtp.logger.info(f"Saving trained models in {os.path.abspath(output_dir)}.")

    for tree, name in [
        (base_model, "init_model"),
        (meta_learned_model, "learned_model"),
        (meta_learner, "learner"),
        (metrics, "train_metrics"),
    ]:
        mtpu.serialise_tree(tree, name, output_dir)

    mtpu.serialise_array(meta_losses, "meta_losses", output_dir)


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="meta_train")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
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

    if cfg.load_train_checkpoint:
        model = mtpu.load_tree(
            model, cfg.load_train_checkpoint, "learned_model"
        )

    design_parameterisation = get_design_parameterisation(cfg)

    # Set up the optimisers and loss functions
    task_loss, meta_loss = get_loss_functions(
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

    task_opt = optax.adam(cfg.meta_learner.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(cfg.meta_learner.outer_lr)

    meta_learner_class = mtpl.get_meta_learner_by_name(
        cfg.meta_learner.base_learner
    )
    task_filter, meta_filter = mtpl.get_filters(
        cfg.meta_learner.filter_set, model
    )

    meta_learner = meta_learner_class(
        base_model=model,
        task_opt=task_opt,
        meta_opt=meta_opt,
        task_loss_fn=task_loss,
        meta_loss_fn=meta_loss,
        task_filter=task_filter,
        meta_filter=meta_filter,
    )

    mtp.logger.info(
        f"Training {cfg.meta_learner.name} for "
        f"{cfg.meta_learner.outer_steps} outer steps, "
        f"{cfg.meta_learner.inner_steps} inner steps, "
        f"{cfg.meta_learner.batch_size} task(s) per batch."
    )

    t0 = time.time()

    meta_learner, meta_learned_model, metrics, meta_losses = run_meta_training(
        meta_learner,
        train_path=cfg.dataset.train_path,
        validation_path=cfg.dataset.validation_path,
        batch_size=cfg.meta_learner.batch_size,
        task_steps=cfg.meta_learner.inner_steps,
        meta_steps=cfg.meta_learner.outer_steps,
        seed=cfg.dataset.meta_train_seed,
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Save the results
    serialise(
        meta_learner=meta_learner,
        base_model=model,
        meta_learned_model=meta_learned_model,
        metrics=metrics,
        meta_losses=meta_losses,
    )

    # Run the meta-testing
    t0 = time.time()

    run_meta_testing(
        meta_learner=meta_learner,
        meta_learned_model=meta_learned_model,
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
