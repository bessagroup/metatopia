import os
import time
from functools import partial
from typing import Any, Callable, Tuple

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
from metatopia.filters import get_cone_filter, get_hoyer_filter
from metatopia.utils import (
    plot_compliance_comparison,
    plot_meta_losses,
    plot_validation_designs,
)
from omegaconf import DictConfig, OmegaConf


jax.config.update("jax_enable_x64", True)

absolute_path = os.path.dirname(__file__)

###############################################################################
# Configuration
###############################################################################
def parse_configs(cfg: DictConfig):
    """
    Builds the configuration objects from the Hydra configuration.
    """
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    to_cfg = mtp.TopOptConfig(**cfg_dict["topopt"])
    learner_cfg = mtp.LearnerConfig(**cfg_dict["learner"])
    experiment_cfg = mtp.ExperimentConfig(**cfg_dict["experiment"])

    return to_cfg, learner_cfg, experiment_cfg


###############################################################################
# Data iterators
###############################################################################


def get_train_test_iterators(
    experiment_cfg: mtp.ExperimentConfig,
) -> Tuple[Callable, Callable]:
    
    train_dir = os.path.join(absolute_path, experiment_cfg.data_dir["train"])
    test_dir = os.path.join(absolute_path, experiment_cfg.data_dir["test"])

    train_iterator_fn = mtp.dataset.get_iterator_fn(
        train_dir, experiment_cfg.train_seed
    )
    test_iterator_fn = mtp.dataset.get_iterator_fn(
        test_dir, experiment_cfg.train_seed
    )
    return train_iterator_fn, test_iterator_fn


def get_validation_iterator(experiment_cfg: mtp.ExperimentConfig) -> Callable:
    # [NOTE]: This should be different from the training iterator
    # For now, we a different seed to ensure that the validation
    # iterator is different from the training iterator.
    val_dir = os.path.join(absolute_path, experiment_cfg.data_dir["test"])

    val_iterator_fn = mtp.dataset.get_iterator_fn(
        val_dir, experiment_cfg.validation_seed
    )
    return val_iterator_fn


###############################################################################
# Loss functions
###############################################################################
def get_loss_functions(
    solver: Any, coords: jax.Array
) -> Tuple[Callable, Callable]:

    def inner_loss(params: PyTree, static, sample):
        design_model = eqx.combine(params, static)
        rho = design_model(coords, sample)
        # This is handled by a CPU callback
        compliance = solver(rho, sample)

        loss = compliance / sample["reference_compliance"]
        volume = jnp.mean(rho)
        results = mtp.TopOptResult(compliance=compliance, volume=volume)

        return loss, results

    outer_loss = inner_loss

    return inner_loss, outer_loss


###############################################################################
# Design model definition
###############################################################################
def get_design_model(
    to_cfg: mtp.TopOptConfig, key: jr.PRNGKey, domain_shape: Tuple[int, int]
):
    # Base model
    model = mtp.models.get_nif_model(
        in_features=2,
        hidden_features=256,
        out_features=1,
        omega_0=60.0,
        num_resnet_blocks=2,
        num_layers_per_block=2,
        outermost_linear=True,
        concatenate_context=False,
        embedding_dim=0,
        key=key,
    )

    # Filters used to post-process the design
    filters = [
        get_cone_filter(domain_shape, r_min=to_cfg.r_min),
        get_hoyer_filter(),
    ]

    design_model = mtp.models.DesignModel(
        base_model=model,
        domain_shape=domain_shape,
        filters=filters,
        boost_factor=5.0,
    )

    return design_model


###############################################################################
# Context filters - these are model specific
###############################################################################
def get_context_filters_by_name(name: str, model: eqx.Module):
    name_to_where_fn = {
        "ANIL": lambda m: m.output_layer,
        "CAVIA": lambda m: m.context_params,
        "vanilla": None,
    }
    where = name_to_where_fn[name]
    context_filter = mtp.learners.create_filter_spec(model, where)
    shared_filter = mtp.learners.create_filter_spec(model, where, inverse=True)

    return context_filter, shared_filter


###############################################################################
# Traning loop
###############################################################################
def train(learner, learner_cfg, experiment_cfg):

    train_iterator_fn, test_iterator_fn = get_train_test_iterators(
        experiment_cfg
    )

    trained_model, meta_losses, metrics = mtpl.learn(
        learner=learner,
        train_iterator_fn=train_iterator_fn,
        test_iterator_fn=test_iterator_fn,
        cfg=learner_cfg,
    )

    return learner, trained_model, meta_losses


###############################################################################
# Validation
###############################################################################
def validate(
    learner,
    init_model,
    trained_model,
    meta_losses,
    experiment_cfg,
    coords: jax.Array,
    plot_results: bool = True,
):
    validation_batch_size = experiment_cfg.validation_batch_size
    validation_iterator_fn = get_validation_iterator(experiment_cfg)
    validation_batch = next(
        validation_iterator_fn(
            batch_size=validation_batch_size,
            seed=experiment_cfg.validation_seed,
        )
    )

    params, static = eqx.partition(trained_model, learner.shared_filter)
    params_init, static_init = eqx.partition(init_model, learner.shared_filter)

    mtp.logger.info(f"Validating the model on {validation_batch_size} tasks.")

    (
        (adapted_params, adapted_static),
        losses_meta,
        metrics_meta_inner,
        metrics_meta_outer,
    ) = learner.adapt_and_evaluate(
        params,
        static,
        validation_batch,
        validation_batch,
        experiment_cfg.validation_steps,
    )

    (
        (adapted_params_init, adapted_static_init),
        losses_std,
        metrics_std_inner,
        metrics_std_outer,
    ) = learner.adapt_and_evaluate(
        params_init,
        static_init,
        validation_batch,
        validation_batch,
        experiment_cfg.validation_steps,
    )

    mean_std_loss = jnp.mean(losses_std)
    mean_meta_loss = jnp.mean(losses_meta)

    mtp.logger.info(f"{'Validation loss (standard):':<30}{mean_std_loss:.4f}")
    mtp.logger.info(f"{'Validation loss (meta):':<30}{mean_meta_loss:.4f}")

    n_plots = min(experiment_cfg.validation_batch_size, 4)
    mtp.logger.info("Done.")

    if plot_results:
        plot_meta_losses(meta_losses)

        # Generate designs for plotting
        @partial(jax.vmap, in_axes=(0, None, 0))
        def multi_generate_design(params, static, sample):
            model = eqx.combine(params, static)
            return model(coords, sample)

        # [NOTE]: It would be more efficient to generate n_plots designs
        designs_meta = multi_generate_design(
            adapted_params, adapted_static, validation_batch
        )
        designs_standard = multi_generate_design(
            adapted_params_init, adapted_static_init, validation_batch
        )

        plot_validation_designs(
            designs_standard,
            designs_meta,
            metrics_std_outer,
            metrics_meta_outer,
            n_plots=n_plots,
        )

        # [NOTE] We use inner metrics here cause we want to look at
        # the compliance throughout task adapatation
        plot_compliance_comparison(
            metrics_meta_inner, metrics_std_inner, n_plots
        )

    return None


###############################################################################
# Model serialisation and loading
###############################################################################
def serialise(learner, init_model, trained_model, meta_losses):
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    mtp.logger.info(f"Saving trained models in {os.path.abspath(output_dir)}.")

    # 6a. Save the trained models
    eqx.tree_serialise_leaves(f"{output_dir}/init_model.eqx", init_model)

    eqx.tree_serialise_leaves(f"{output_dir}/trained_model.eqx", trained_model)

    # Save the meta-learner (for validation/ further training)
    eqx.tree_serialise_leaves(f"{output_dir}/learner.eqx", learner)

    # Save the meta-losses as arrays - easier to load and plot
    with open(f"{output_dir}/meta_losses.npy", "wb") as f:
        jnp.save(f, meta_losses)


def load_model(
    experiment_cfg: mtp.ExperimentConfig,
    generic_model: PyTree,
    generic_learner: PyTree,
):

    resume_checkpoint = experiment_cfg.resume_checkpoint

    if not os.path.isdir(resume_checkpoint):
        raise FileNotFoundError(
            "The specified resume_checkpoint directory does "
            f"not exist: {resume_checkpoint}"
        )

    learner = eqx.tree_deserialise_leaves(
        f"{resume_checkpoint}/learner.eqx", generic_learner
    )

    trained_model = eqx.tree_deserialise_leaves(
        f"{resume_checkpoint}/trained_model.eqx", generic_model
    )

    init_model = eqx.tree_deserialise_leaves(
        f"{resume_checkpoint}/init_model.eqx", generic_model
    )

    with open(f"{resume_checkpoint}/meta_losses.npy", "rb") as f:
        meta_losses = jnp.load(f)

    return learner, init_model, trained_model, meta_losses


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # 1. Parse the configuration
    to_cfg, learner_cfg, experiment_cfg = parse_configs(cfg)

    # 4. Set up the solver and define loss functions
    domain_shape = (to_cfg.Ny, to_cfg.Nx)
    coords = mtpu.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)

    # 5. Set up the design model
    model_key = jr.PRNGKey(cfg.experiment.model_seed)
    model = get_design_model(to_cfg, model_key, domain_shape)
    init_model = model  # Alias

    # 5. Set up the loss functions
    inner_loss, outer_loss = get_loss_functions(solver, coords)

    # 2. Define the optimisers and the meta-learner
    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    learner_name = experiment_cfg.base_learner
    context_name = experiment_cfg.context_learner

    base_learner_id = mtpl.get_learner_by_name(learner_name)

    context_filter, shared_filter = get_context_filters_by_name(
        context_name, model
    )

    # 7. Set up the meta-learner
    learner = base_learner_id(
        model=model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
        context_filter=context_filter,
        shared_filter=shared_filter,
    )

    # 6. Training loop
    if cfg.experiment.mode == "train":
        mtp.logger.info(
            f"Training {context_name} {learner.name} for "
            f"{learner_cfg.outer_steps} outer "
            f"and {learner_cfg.inner_steps} inner steps."
        )
        t0 = time.time()
        learner, trained_model, meta_losses = train(
            learner, learner_cfg, experiment_cfg
        )
        t1 = time.time()
        elapsed = t1 - t0
        mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")
        # Sasve the results
        serialise(
            learner=learner,
            init_model=model,
            trained_model=trained_model,
            meta_losses=meta_losses,
        )

    elif cfg.experiment.mode == "load":
        # [NOTE]: This will only work correctly if the model in checkpoint
        # is the same as the one defined above
        mtp.logger.info("Loading a training checkpoint.")
        learner, init_model, trained_model, meta_losses = load_model(
            experiment_cfg, model, learner
        )

    t0 = time.time()

    # 10. Validation
    validate(
        learner=learner,
        init_model=model,
        trained_model=trained_model,
        meta_losses=meta_losses,
        experiment_cfg=experiment_cfg,
        coords=coords,
        plot_results=True,
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Validation completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
    print(os.getcwd())
    absolute_path = os.path.dirname(__file__)
    relative_path = "data"
    full_path = os.path.join(absolute_path, relative_path)

    print("FULL PATH", full_path)

    # Test if it's possible to load the data
    train_iterator_fn = mtp.dataset.get_iterator_fn(full_path, 0)
    iterator = train_iterator_fn(batch_size=1)
    batch = next(iterator)

    print(batch)
