import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax

import metatopia as mtp
import metatopia.utils as mtpu
from metatopia.learners import Reptile, MAML
from typing import Callable
import optax
import optimistix as optx
from functools import partial

import hydra
from omegaconf import DictConfig, OmegaConf

import time

jax.config.update("jax_enable_x64", True)


###############################################################################
# Custom objects for storing results and hyperparameters
###############################################################################
class Result(eqx.Module):
    compliance: float
    volume: float


###############################################################################
# Configuration
###############################################################################
def build_configs(cfg: DictConfig):
    """
    Builds the configuration objects from the Hydra configuration.
    """
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    to_cfg = mtp.TopOptConfig(**cfg_dict["topopt"])
    dataset_cfg = mtp.DatasetConfig(**cfg_dict["dataset"])
    learner_cfg = mtp.LearnerConfig(**cfg_dict["learner"])

    return to_cfg, dataset_cfg, learner_cfg


###############################################################################
# Loss function
###############################################################################
def get_design_generator(to_cfg: mtp.TopOptConfig):
    hoyer_filter = mtp.filters.get_hoyer_filter(to_cfg)
    cone_filter = mtp.filters.get_cone_filter(to_cfg)
    coords = mtpu.get_grid_coords((to_cfg.Nx, to_cfg.Ny))

    def generate_design(params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(coords)

        # Boosting the values before filtering
        rho = 10 * rho
        rho = cone_filter(rho)
        rho = hoyer_filter(rho)
        return rho

    return generate_design


def get_design_loss(to_cfg: mtp.TopOptConfig):
    # Set up the FEA solver
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    generate_design = get_design_generator(to_cfg)
    ref_design = to_cfg.target_vf * jnp.ones((to_cfg.Nx, to_cfg.Ny))

    def design_loss(params, static, sample):
        problem = sample
        rho = generate_design(params, static).reshape(to_cfg.Nx, to_cfg.Ny)

        ref_compliance = solver(ref_design, problem)
        compliance = solver(rho, problem) / ref_compliance
        results = Result(compliance=compliance, volume=jnp.mean(rho))

        # In this simple case, compliance is the loss
        return compliance, results

    return design_loss


def save_results(init_params, meta_params, static):
    meta_model = eqx.combine(meta_params, static)
    standard_model = eqx.combine(init_params, static)

    # Save the models - need to fiish this
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    mtp.logger.info(f"Saving trained models in {output_dir}.")
    eqx.tree_serialise_leaves(f"{output_dir}/meta_model.eqx", meta_model)
    eqx.tree_serialise_leaves(f"{output_dir}/standard_model.eqx",
                              standard_model)


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    to_cfg, dataset_cfg, learner_cfg = build_configs(cfg)
    model_key, data_key, val_key = jr.split(jr.PRNGKey(cfg.experiment.key), 3)

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain_shape=(to_cfg.Nx, to_cfg.Ny),
        target_vf=to_cfg.target_vf,
        p_edge=100.0,
        min_distance=10)

    task_generator = mtp.TaskGenerator(batch_size=dataset_cfg.batch_size,
                                       generator_fn=generator_fn)

    generate_design = get_design_generator(to_cfg)
    loss_fn = get_design_loss(to_cfg)

    inner_loss = outer_loss = loss_fn

    model = mtp.models.get_siren_model(in_features=2,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)

    init_params, static = eqx.partition(model, eqx.is_inexact_array)

    learner = Reptile(params=init_params,
                      static=static,
                      inner_loss_fn=inner_loss,
                      outer_loss_fn=outer_loss,
                      inner_opt=inner_opt,
                      task_generator=task_generator,
                      meta_opt=meta_opt,
                      learner_cfg=learner_cfg,
                      log_every_n=1)

    ####################################################################
    # Training
    ####################################################################
    mtp.logger.info(
        f"Starting a meta-training loop with {learner_cfg.outer_steps} outer "
        f"and {learner_cfg.inner_steps} inner steps.")

    t0 = time.time()
    meta_params, meta_losses, metrics = learner(data_key)
    elapsed = time.time() - t0

    mtp.logger.info(f"Meta-training completed in {elapsed:.3f} seconds.")
    n_solves = learner_cfg.outer_steps * learner_cfg.inner_steps

    if n_solves > 0:
        mtp.logger.info(
            f"Time per inner step: {elapsed/n_solves:.3f} seconds.")

    ######################################################################
    # Serialisation
    ######################################################################
    meta_model = eqx.combine(meta_params, static)
    standard_model = eqx.combine(init_params, static)

    # Save the models - need to fiish this
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    mtp.logger.info(f"Saving trained models in {output_dir}.")
    eqx.tree_serialise_leaves(f"{output_dir}/meta_model.eqx", meta_model)
    eqx.tree_serialise_leaves(f"{output_dir}/standard_model.eqx",
                              standard_model)

    ####################################################################
    # Validation
    ####################################################################
    mtp.logger.info(f"Starting validation.")
    t0 = time.time()

    # Make a new task generator
    validation_batch_size = 4
    validation_steps = learner_cfg.inner_steps
    task_generator = mtp.TaskGenerator(batch_size=validation_batch_size,
                                       generator_fn=generator_fn)

    # Get new (in-distribution) designs and adapt them
    validation_batch, _ = task_generator(key=val_key)

    # Get the adapted parameters
    adapted_params_meta, meta_metrics = learner.multi_task_rollout(
        meta_params, validation_batch, validation_steps)
    adapted_params_standard, standard_metrics = learner.multi_task_rollout(
        init_params, validation_batch, validation_steps)

    def multi_generate_designs(params, static):
        designs = jax.vmap(generate_design, in_axes=(0, None))(params, static)
        return designs.reshape(validation_batch_size, to_cfg.Nx, to_cfg.Ny)

    final_designs_meta = multi_generate_designs(adapted_params_meta, static)

    final_designs_standard = multi_generate_designs(adapted_params_standard,
                                                    static)

    compliances_meta = meta_metrics.compliance[:, -1]
    compliances_standard = standard_metrics.compliance[:, -1]
    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Validation completed in {elapsed:.3f} seconds.")

    # Plot validation designs
    mtpu.plot_validation_designs(final_designs_standard, final_designs_meta,
                                 compliances_standard, compliances_meta)

    if learner_cfg.outer_steps > 0:
        mtpu.plot_meta_losses(meta_losses)

    mtp.logger.info(f"Done.")


if __name__ == "__main__":
    main()
