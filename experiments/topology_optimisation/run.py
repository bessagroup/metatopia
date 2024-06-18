import os
import time
from functools import partial

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
import metatopia.utils as mtpu
import optax
from metatopia import Problem
from metatopia.filters import get_cone_filter, get_hoyer_filter
from metatopia.learners import learn
from omegaconf import DictConfig, OmegaConf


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
    to_cfg, learner_cfg = build_configs(cfg)

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    key = jr.PRNGKey(cfg.experiment.seed)
    model_key, train_key, val_key = jr.split(key, 3)

    nif = mtp.models.get_nif_model(
        in_features=2,
        hidden_features=256,
        out_features=1,
        omega_0=60.0,
        num_resnet_blocks=2,
        num_layers_per_block=2,
        outermost_linear=True,
        concatenate_context=False,
        embedding_dim=0,
        key=model_key,
    )

    domain_shape = (to_cfg.Ny, to_cfg.Nx)

    filters = [
        get_cone_filter(domain_shape, r_min=to_cfg.r_min),
        get_hoyer_filter(),
    ]

    design_model = mtp.models.DesignModel(
        base_model=nif,
        domain_shape=domain_shape,
        filters=filters,
        boost_factor=5.0,
    )

    data_dir = "experiments/dali/g_data/dataset_1k/dataset_1k"
    iterator_fn = mtp.dataset.get_iterator_fn(data_dir)

    # 4. Set up the solver and define the loss function
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    coords = mtpu.get_grid_coords(domain_shape)

    def inner_loss(params, static, sample):
        # This happens on the GPU
        design_model = eqx.combine(params, static)
        rho = design_model(coords, sample)
        # This is handled by a CPU callback
        compliance = solver(rho, sample)

        loss = compliance / sample["reference_compliance"]
        volume = jnp.mean(rho)
        results = mtp.TopOptResult(compliance=compliance, volume=volume)

        return loss, results

    outer_loss = inner_loss

    base_learner = mtp.learners.Reptile(
        model=design_model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
    )

    mtp.logger.info(
        "Training  for "
        f"{learner_cfg.outer_steps} outer "
        f"and {learner_cfg.inner_steps} inner steps."
    )

    def get_context_filters_by_name(name: str, model: eqx.Module):
        name_to_where_fn = {
            "ANIL": lambda m: m.output_layer,
            "CAVIA": lambda m: m.context_params,
            "vanilla": None,
        }
        where = name_to_where_fn[name]
        context_filter = mtp.learners.create_filter_spec(model, where)
        shared_filter = mtp.learners.create_filter_spec(
            model, where, inverse=True
        )
        return shared_filter, context_filter

    context_name = "vanilla"
    shared_filter, context_filter = get_context_filters_by_name(
        context_name, design_model
    )

    learner = mtp.learners.ContextMetaLearner(
        base_learner=base_learner,
        shared_filter=shared_filter,
        context_filter=context_filter,
    )

    # 6. Training loop
    t0 = time.time()

    learned_meta_model, meta_losses, metrics = learn(
        learner=base_learner,
        cfg=learner_cfg,
        task_iterator_fn=iterator_fn,
        seed=1,
    )

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # # 5a. Set up the meta-learner and train!
    # algo_name = cfg.experiment.algorithm
    # learner_algo = mtp.learners.get_learner_by_name(algo_name)

    # learner = learner_algo(
    #     model=design_model,
    #     inner_loss_fn=inner_loss,
    #     outer_loss_fn=outer_loss,
    #     inner_opt=inner_opt,
    #     meta_opt=meta_opt,
    #     log_every_n=1,
    # )

    # ####################################################################
    # # Training
    # ####################################################################
    # def train():
    #     mtp.logger.info(
    #         (
    #             f"Starting a {algo_name} meta-training loop with "
    #             f"{learner_cfg.outer_steps} outer "
    #             f"and {learner_cfg.inner_steps} inner steps, "
    #             f"batch_size of {learner_cfg.batch_size}."
    #         )
    #     )

    #     t0 = time.time()
    #     meta_model, meta_losses, metrics = eqx.filter_jit(learn)(
    #         learner, learner_cfg, task_generator_fn, key=train_key
    #     )

    #     elapsed = time.time() - t0

    #     mtp.logger.info(f"Meta-training completed in {elapsed:.3f} seconds.")

    #     if learner_cfg.outer_steps > 0:
    #         mtp.logger.info(
    #             "Time per outer step: "
    #             f"{elapsed/learner_cfg.outer_steps:.3f} seconds."
    #         )

    #     return learner, meta_model, meta_losses, metrics

    # def serialise(learner, meta_model, standard_model, meta_losses):

    #     output_dir = (
    #         hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    #     )

    #     mtp.logger.info(
    #         f"Saving trained models in {os.path.abspath(output_dir)}."
    #     )

    #     # 6a. Save the trained models
    #     eqx.tree_serialise_leaves(
    #         f"{output_dir}/standard_model.eqx", standard_model
    #     )

    #     eqx.tree_serialise_leaves(f"{output_dir}/meta_model.eqx", meta_model)

    #     # Save the meta-learner (for validation/ further training)
    #     eqx.tree_serialise_leaves(f"{output_dir}/learner.eqx", learner)

    #     # Save the meta-losses as arrays - easier to load and plot
    #     with open(f"{output_dir}/meta_losses.npy", "wb") as f:
    #         jnp.save(f, meta_losses)

    # if cfg.experiment.train:
    #     learner, meta_model, meta_losses, metrics = train()
    #     standard_model = learner.model
    #     serialise(learner, meta_model, standard_model, meta_losses)
    # else:
    #     # 5b. Load the trained models
    #     resume_checkpoint = cfg.experiment.resume_checkpoint
    #     if not os.path.isdir(resume_checkpoint):
    #         raise FileNotFoundError(
    #             f"The specified resume_checkpoint directory does not exist: {resume_checkpoint}"
    #         )

    #     learner = eqx.tree_deserialise_leaves(
    #         f"{resume_checkpoint}/learner.eqx", learner)

    #     generic_model = eqx.combine(learner.params, learner.static)

    #     meta_model = eqx.tree_deserialise_leaves(
    #         f"{resume_checkpoint}/meta_model.eqx", generic_model)

    #     standard_model = eqx.tree_deserialise_leaves(
    #         f"{resume_checkpoint}/standard_model.eqx", generic_model)

    #     meta_params, static = eqx.partition(meta_model, eqx.is_array)
    #     init_params, static = eqx.partition(standard_model, eqx.is_array)

    #     with open(f"{resume_checkpoint}/meta_losses.npy", "rb") as f:
    #         meta_losses = jnp.load(f)

    ####################################################################
    # Validation
    ####################################################################
    mtp.logger.info("Starting validation.")
    t0 = time.time()

    val_iterator_fn = mtp.dataset.get_iterator_fn(data_dir)
    val_batch_size = cfg.experiment.validation_batch_size

    val_iterator = val_iterator_fn(batch_size=val_batch_size, seed=1)

    val_batch = mtp.dataset.get_next(val_iterator)

    if cfg.experiment.validation_inner_steps is None:
        val_steps = learner_cfg.inner_steps
    else:
        val_steps = cfg.experiment.validation_inner_steps

    # context_params, context_static = eqx.partition(
    #     learned_meta_model, context_filter
    # )

    # context_params, context_static = eqx.partition(
    #     learned_meta_model, context_filter
    # )

    filter_spec = context_filter
    params, static = eqx.partition(learned_meta_model, filter_spec)
    params_init, static_init = eqx.partition(design_model, filter_spec)

    adapted_params, losses_meta, metrics_meta = learner.adapt_and_evaluate(
        params,
        static,
        val_batch,
        val_steps,
    )

    adapted_params_init, losses_init, metrics_standard = (
        learner.adapt_and_evaluate(
            params_init,
            static_init,
            val_batch,
            val_steps,
        )
    )

    mean_std_loss = jnp.mean(losses_init)
    mean_meta_loss = jnp.mean(losses_meta)

    mtp.logger.info(f"{'Validation loss (standard):':<30}{mean_std_loss:.4f}")
    mtp.logger.info(f"{'Validation loss (meta):':<30}{mean_meta_loss:.4f}")

    # # Make a new task generator
    # validation_batch_size = cfg.experiment.validation_batch_size
    # validation_steps = cfg.experiment.validation_inner_steps

    # # TODO: Move this to configs
    # if validation_batch_size is None:
    #     validation_batch_size = learner_cfg.batch_size

    # if validation_steps is None:
    #     validation_steps = learner_cfg.inner_steps

    # # Get new (in-distribution) designs and adapt them
    # validation_batch, _ = task_generator_fn(
    #     batch_size=validation_batch_size, key=val_key
    # )

    # # Get the adapted parameters from two starting points (meta and standard)
    # meta_params, static = eqx.partition(meta_model, eqx.is_array)
    # init_params, _ = eqx.partition(standard_model, eqx.is_array)

    # adapted_from_meta, losses_from_meta, meta_results = learner.adapt(
    #     meta_params, static, validation_batch, validation_steps
    # )

    # adapted_from_standard, losses_from_standard, standard_results = (
    #     learner.adapt(init_params, static, validation_batch, validation_steps)
    # )

    @partial(jax.vmap, in_axes=(0, None, 0))
    def multi_generate_design(params, static, sample):
        model = eqx.combine(params, static)
        return model(coords, sample)

    designs_meta = multi_generate_design(adapted_params, static, val_batch)
    designs_standard = multi_generate_design(
        adapted_params_init, static, val_batch
    )

    # t1 = time.time()
    # elapsed = t1 - t0
    # mtp.logger.info(f"Validation completed in {elapsed:.3f} seconds.")

    # # # Plot validation designs
    # avg_final_loss_meta = jnp.mean(losses_from_meta[:, -1])
    # avg_final_loss_standard = jnp.mean(losses_from_standard[:, -1])

    # mtp.logger.info(
    #     f"Average loss (validation set):"
    #     f" Meta: {avg_final_loss_meta:.5f},"
    #     f" Standard: {avg_final_loss_standard:.5f}"
    # )

    n_plots = min(val_batch_size, 4)

    mtpu.plot_validation_designs(
        designs_standard,
        designs_meta,
        n_plots=n_plots,
    )

    if learner_cfg.outer_steps > 0:
        mtpu.plot_meta_losses(meta_losses)

    # mtpu.plot_compliance_comparison(
    #     meta_results, standard_results, n_plots=n_plots
    # )

    # mtp.logger.info("Done.")


if __name__ == "__main__":
    main()
