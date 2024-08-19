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
from jaxtyping import PyTree
from omegaconf import DictConfig, OmegaConf

from common import (
    get_loss_functions,
    run_meta_testing,
    TopOptResult,
)

from metatopia.models import get_design_parameterisation


jax.config.update("jax_enable_x64", True)

###############################################################################
# Load previous model
###############################################################################


def load_model(
    generic_model: PyTree,
    generic_learner: PyTree,
    generic_metrics: PyTree,
    load_checkpoint: str,
    init_checkpoint: str,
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

    init_model = eqx.tree_deserialise_leaves(
        f"{init_checkpoint}/init_model.eqx", generic_model
    )

    metrics = eqx.tree_deserialise_leaves(
        f"{load_checkpoint}/train_metrics.eqx", generic_metrics
    )

    with open(f"{load_checkpoint}/meta_losses.npy", "rb") as f:
        meta_losses = jnp.load(f)

    return learner, init_model, learned_model, metrics, meta_losses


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

    cfg_init = OmegaConf.load(
        join(init_checkpoint, ".hydra/config.yaml")
    )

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

    metrics_shape = (
        cfg_train.meta_learner.outer_steps,
        cfg_train.meta_learner.batch_size,
    )

    generic_metrics = TopOptResult(
        compliance=jnp.zeros(metrics_shape),
        volume=jnp.zeros(metrics_shape),
    )

    mtp.logger.info("Loading a checkpoint.")

    learner, init_model, learned_model, metrics, meta_losses = load_model(
        model,
        learner,
        generic_metrics,
        cfg_eval.load_checkpoint,
        init_checkpoint,
    )

    # Run the meta-testing
    t0 = time.time()

    run_meta_testing(
        learner=learner,
        learned_model=learned_model,
        meta_losses=meta_losses,
        cfg_eval=cfg_eval,
        cfg_train=cfg_train,
        cfg_init=cfg_init,
        coords=coords,
        plot_results=cfg_eval.plot_results,
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Meta-testing completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
