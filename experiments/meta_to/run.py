import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax

import metatopia as mtp
import metatopia.utils as mtpu
from metatopia.filters import get_hoyer_filter, get_cone_filter
from metatopia.learners import Reptile, MAML, learn
from typing import Callable, Sequence, NamedTuple, List, Tuple
import optax
from functools import partial, reduce
import os

import hydra
from omegaconf import DictConfig, OmegaConf

import time

jax.config.update("jax_enable_x64", True)


###############################################################################
# Configuration
###############################################################################
def build_configs(cfg: DictConfig):
    """
    Builds the configuration objects from the Hydra configuration.
    """
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    to_cfg = mtp.TopOptConfig(**cfg_dict["topopt"])
    learner_cfg = mtp.LearnerConfig(**cfg_dict["learner"])

    return to_cfg, learner_cfg


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:

    # 0. Extract the Hydra config
    to_cfg, learner_cfg = build_configs(cfg)

    # 1. Define the optimisers
    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    key = jr.PRNGKey(cfg.experiment.seed)
    model_key, train_key, val_key = jr.split(key, 3)

    # 2. Define the neural reparameterisation model
    siren = mtp.models.get_siren_model(in_features=2,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)

    domain_shape = (to_cfg.Nx, to_cfg.Ny)

    filters = [
        lambda rho, _: 10.0 * rho,  # Boosting the values before filtering
        get_cone_filter(domain_shape, r_min=to_cfg.r_min),
        get_hoyer_filter(),
    ]

    design_model = mtp.models.DesignModel(base_model=siren,
                                          domain_shape=domain_shape,
                                          filters=filters)

    init_params, static = eqx.partition(design_model, eqx.is_inexact_array)

    # 3. Set up a pseudorandom task generator and sample preprocessor
    task_generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain_shape=domain_shape,
        p_edge=100.0,
        min_distance=to_cfg.Nx // 2,
        target_vf=0.1)

    # task_generator_fn = mtp.dataset.get_2D_mock_problem_generator_fn(
    #     domain_shape=domain_shape,
    #     p_edge=100.0,
    #     min_distance=to_cfg.Nx // 2,
    #     target_vf=0.1,
    #     n_tasks=5,
    #     fixed_key=jr.PRNGKey(0))

    def preprocess_sample(sample) -> mtp.Problem:
        """
        This function calculates the reference compliance for a given sample, 
        which is passed to the loss function to avoid recalculating it at every
        inner step.
        """
        ref_design = design_model(coords, sample)
        reference_compliance = solver(ref_design, sample)
        get_leaf = lambda t: t.reference_compliance
        return eqx.tree_at(get_leaf,
                           sample,
                           reference_compliance,
                           is_leaf=lambda x: x is None)

    # 4. Set up the solver and deifne the loss function
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    coords = mtpu.get_grid_coords(domain_shape)

    def inner_loss(params, static, sample):
        model = eqx.combine(params, static)
        rho = model(coords, sample)
        compliance = solver(rho, sample)
        loss = compliance / sample.reference_compliance
        volume = jnp.mean(rho)
        results = mtp.TopOptResult(compliance=compliance, volume=volume)

        return loss, results

    outer_loss = inner_loss

    # 5a. Set up the meta-learner and train!
    algo_name = cfg.experiment.algorithm

    learner_algo = mtp.learners.get_learner_by_name(algo_name)
    learner = learner_algo(init_params=init_params,
                           static=static,
                           inner_loss_fn=inner_loss,
                           outer_loss_fn=outer_loss,
                           inner_opt=inner_opt,
                           meta_opt=meta_opt,
                           task_generator_fn=task_generator_fn,
                           learner_cfg=learner_cfg,
                           preprocess_sample_fn=preprocess_sample,
                           log_every_n=1)

    ####################################################################
    # Training
    ####################################################################
    def train():
        mtp.logger.info((f"Starting a {algo_name} meta-training loop with "
                         f"{learner_cfg.outer_steps} outer "
                         f"and {learner_cfg.inner_steps} inner steps, "
                         f"batch_size of {learner_cfg.batch_size}."))

        t0 = time.time()
        meta_params, meta_losses, metrics = learn(learner, train_key)
        elapsed = time.time() - t0

        mtp.logger.info(f"Meta-training completed in {elapsed:.3f} seconds.")

        if learner_cfg.outer_steps > 0:
            mtp.logger.info("Time per outer step: "
                            f"{elapsed/learner_cfg.outer_steps:.3f} seconds.")

        return learner, meta_params, meta_losses, metrics

    def serialise(learner, meta_model, standard_model, meta_losses):

        output_dir = hydra.core.hydra_config.HydraConfig.get(
        ).runtime.output_dir

        mtp.logger.info(
            f"Saving trained models in {os.path.abspath(output_dir)}.")

        # 6a. Save the trained models
        eqx.tree_serialise_leaves(f"{output_dir}/standard_model.eqx",
                                  standard_model)

        eqx.tree_serialise_leaves(f"{output_dir}/meta_model.eqx", meta_model)

        # Save the meta-learner (for validation/ further training)
        eqx.tree_serialise_leaves(f"{output_dir}/learner.eqx", learner)

        # Save the meta-losses as arrays - easier to load and plot
        with open(f"{output_dir}/meta_losses.npy", "wb") as f:
            jnp.save(f, meta_losses)

    if cfg.experiment.train:
        learner, meta_params, meta_losses, metrics = train()

        meta_model = eqx.combine(meta_params, static)
        standard_model = eqx.combine(init_params, static)

        serialise(learner, meta_model, standard_model, meta_losses)
    else:
        # 5b. Load the trained models
        resume_checkpoint = cfg.experiment.resume_checkpoint
        if not os.path.isdir(resume_checkpoint):
            raise FileNotFoundError(
                f"The specified resume_checkpoint directory does not exist: {resume_checkpoint}"
            )

        learner = eqx.tree_deserialise_leaves(
            f"{resume_checkpoint}/learner.eqx", learner)

        generic_model = eqx.combine(learner.init_params, learner.static)

        meta_model = eqx.tree_deserialise_leaves(
            f"{resume_checkpoint}/meta_model.eqx", generic_model)

        standard_model = eqx.tree_deserialise_leaves(
            f"{resume_checkpoint}/standard_model.eqx", generic_model)

        meta_params, static = eqx.partition(meta_model, eqx.is_inexact_array)
        init_params, static = eqx.partition(standard_model,
                                            eqx.is_inexact_array)

        with open(f"{resume_checkpoint}/meta_losses.npy", "rb") as f:
            meta_losses = jnp.load(f)

    ####################################################################
    # Validation
    ####################################################################
    mtp.logger.info(f"Starting validation.")
    t0 = time.time()

    # Make a new task generator
    validation_batch_size = cfg.experiment.validation_batch_size
    validation_steps = cfg.experiment.validation_inner_steps

    if validation_batch_size is None:
        validation_batch_size = learner_cfg.batch_size

    if validation_steps is None:
        validation_steps = learner_cfg.inner_steps

    # Get new (in-distribution) designs and adapt them
    validation_batch, _ = task_generator_fn(batch_size=validation_batch_size,
                                            key=val_key)

    # Get the adapted parameters from two starting points (meta and standard)
    adapted_from_meta, losses_from_meta, metrics_from_meta = learner.adapt(
        meta_params, validation_batch, validation_steps)
    adapted_from_standard, losses_from_standard, metrics_from_standard = learner.adapt(
        init_params, validation_batch, validation_steps)

    @partial(jax.vmap, in_axes=(0, None, 0))
    def multi_generate_design(params, static, sample):
        model = eqx.combine(params, static)
        return model(coords, sample)

    final_designs_meta = multi_generate_design(adapted_from_meta, static,
                                               validation_batch)
    final_designs_standard = multi_generate_design(adapted_from_standard,
                                                   static, validation_batch)

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Validation completed in {elapsed:.3f} seconds.")

    # # Plot validation designs
    compliances_meta = metrics_from_meta.compliance[:, -1]
    compliances_standard = metrics_from_standard.compliance[:, -1]

    avg_final_loss_meta = jnp.mean(losses_from_meta[:, -1])
    avg_final_loss_standard = jnp.mean(losses_from_standard[:, -1])

    mtp.logger.info(f"Average loss (validation set):"
                    f" Meta: {avg_final_loss_meta:.5f},"
                    f" Standard: {avg_final_loss_standard:.5f}")

    n_plots = min(validation_batch_size, 4)
    mtpu.plot_validation_designs(final_designs_standard,
                                 final_designs_meta,
                                 compliances_standard,
                                 compliances_meta,
                                 validation_batch,
                                 n_plots=n_plots)

    if learner_cfg.outer_steps > 0:
        mtpu.plot_meta_losses(meta_losses)

    mtpu.plot_compliance_comparison(metrics_from_meta,
                                    metrics_from_standard,
                                    n_plots=n_plots)
    mtp.logger.info(f"Done.")


if __name__ == "__main__":
    main()
