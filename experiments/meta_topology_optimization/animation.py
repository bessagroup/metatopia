# 1. Set up and load a model
# 2. Set up the optimisers and loss functions
# 3. Run the meta-testing but generate designs at each step and save as images
# 4. Put all the images into a gif


import os  # noqa: I001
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
from omegaconf import DictConfig, OmegaConf

from common import (
    get_loss_functions,
    create_animation,
    load_model,
    adapt_until_convergence_w_state,
)

from metatopia.models import get_design_parameterisation


jax.config.update("jax_enable_x64", True)

###############################################################################
# Load previous model
###############################################################################


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="meta_test")
def main(cfg_eval: DictConfig) -> None:
    # Load the original config file for a re-run
    cfg_train = OmegaConf.load(
        join(cfg_eval.load_checkpoint, ".hydra/config.yaml")
    )

    if cfg_eval.init_checkpoint is None:
        init_checkpoint = cfg_eval.load_checkpoint
    else:
        init_checkpoint = cfg_eval.init_checkpoint

    cfg_init = OmegaConf.load(join(init_checkpoint, ".hydra/config.yaml"))

    # Set up the solver and define loss functions
    domain_shape = (cfg_eval.top_opt.Ny, cfg_eval.top_opt.Nx)
    coords = mtpu.get_grid_coords(domain_shape)

    solver = mtp.solver.setup_solver_cvxopt(cfg_eval.top_opt)

    # Create a random key for use in the script
    key = jr.PRNGKey(cfg_train.seed)
    model_key, learner_key = jr.split(key)

    # Set up the design model
    model = mtp.models.get_model_by_name(cfg_train.base_model.name)(
        key=model_key, **cfg_train.base_model.hyperparameters
    )

    design_parameterisation = get_design_parameterisation(cfg_eval)
    # Set up the optimisers and loss functions
    inner_loss, outer_loss = get_loss_functions(
        solver, coords, design_parameterisation, cfg_train.strain_energy_input
    )

    inner_loss_thresholded, _ = get_loss_functions(
        solver,
        coords,
        design_parameterisation,
        cfg_train.strain_energy_input,
        threshold=True,
    )

    inner_opt = optax.adam(cfg_train.meta_learner.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(cfg_train.meta_learner.outer_lr)

    base_learner = mtpl.get_learner_by_name(
        cfg_train.meta_learner.base_learner
    )

    context_filter, shared_filter = mtpl.get_filter_set_by_name(
        cfg_train.meta_learner.filter_set, model
    )

    learner = base_learner(
        model=model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
        context_filter=context_filter,
        shared_filter=shared_filter,
        cfg=cfg_train.meta_learner,
    )

    mtp.logger.info("Loading a checkpoint.")

    learner, learned_model, meta_losses = load_model(
        model,
        learner,
        cfg_eval.load_checkpoint,
    )

    mtp.logger.info("Creating an animation.")
    # Run the meta-testing
    t0 = time.time()

    create_animation(
        learner=learner,
        learned_model=learned_model,
        meta_losses=meta_losses,
        cfg_eval=cfg_eval,
        cfg_train=cfg_train,
        cfg_init=cfg_init,
        coords=coords,
        plot_results=cfg_eval.plot_results,
        threshold_loss_fn=inner_loss_thresholded,
        problem_id=617,
    )

    # 30392, 30461 is quite a good one in distribution
    # 617 is the typical ood

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Meta-testing completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
