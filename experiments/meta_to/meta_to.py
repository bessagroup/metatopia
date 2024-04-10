import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax

import metatopia as mtp
import metatopia.utils as mtpu
from metatopia.learners import Reptile, MAML

import optax
import optimistix as optx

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
        rho = cone_filter(rho)
        rho = hoyer_filter(rho)
        return rho

    return generate_design


def get_design_loss(to_cfg: mtp.TopOptConfig):
    # Set up the FEA solver
    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    generate_design = get_design_generator(to_cfg)

    def design_loss(params, args):
        static, sample = args
        problem = sample
        rho = generate_design(params, static)
        rho = rho.reshape(to_cfg.Nx, to_cfg.Ny)
        rho_ref = jnp.ones_like(rho) * to_cfg.target_vf

        # compliance_ref = solver(rho_ref, problem)
        compliance = solver(rho, problem)
        compliance_ref = solver(rho_ref, problem)

        return compliance/compliance_ref

    return design_loss


###############################################################################
# Main
###############################################################################

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # Step 0: Problem setup
    to_cfg, dataset_cfg, learner_cfg = build_configs(cfg)
    model_key, data_key, val_key = jr.split(jr.PRNGKey(cfg.experiment.key), 3)

    inner_opt = optx.OptaxMinimiser(
        optax.adam(learner_cfg.inner_lr, eps_root=1e-8),
        1e-5,
        1e-5,
    )
    meta_opt = optax.adam(learner_cfg.outer_lr)

    generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain_shape=(to_cfg.Nx, to_cfg.Ny),
        target_vf=to_cfg.target_vf,
        p_edge=100.0,
        min_distance=5)

    task_generator = mtp.TaskGenerator(batch_size=dataset_cfg.batch_size,
                                       generator_fn=generator_fn)

    generate_design = get_design_generator(to_cfg)
    inner_loss = outer_loss = get_design_loss(to_cfg)

    model = mtp.models.get_siren_model(in_features=2,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)

    params, static = eqx.partition(model, eqx.is_inexact_array)

    learner = Reptile(params=params,
                   static=static,
                   inner_loss_fn=inner_loss,
                   outer_loss_fn=outer_loss,
                   inner_opt=inner_opt,
                   task_generator=task_generator,
                   meta_opt=meta_opt,
                   learner_cfg=learner_cfg,
                   log_every_n=1)

    # Step 1: Meta-training
    mtp.logger.info(
        f"Starting a meta-training loop with {learner_cfg.outer_steps} outer "
        f"and {learner_cfg.inner_steps} inner steps.")

    t0 = time.time()
    meta_params, meta_losses = learner(data_key)
    elapsed = time.time() - t0

    mtp.logger.info(f"Meta-training completed in {elapsed:.3f} seconds.")
    n_solves = learner_cfg.outer_steps * learner_cfg.inner_steps

    if n_solves > 0:        
        mtp.logger.info(f"Time per inner step: {elapsed/n_solves:.3f} seconds.")
    mtp.logger.info(f"Starting validation.")

    # Get new (in-distribution) designs and adapt them
    validation_batch, _ = task_generator(key=val_key)

    # Get the adapted parameters
    adapted_params_meta = learner.multi_task_rollout(meta_params,
                                                     validation_batch)
    adapted_params_standard = learner.multi_task_rollout(
        params, validation_batch)

    def multi_generate_designs(params, static):
        designs = jax.vmap(generate_design, in_axes=(0, None))(params, static)
        return designs.reshape(dataset_cfg.batch_size, to_cfg.Nx, to_cfg.Ny)

    final_designs_meta = multi_generate_designs(adapted_params_meta, static)
    final_designs_standard = multi_generate_designs(adapted_params_meta,
                                                    static)

    # Plot validation designs
    mtpu.plot_designs(final_designs_standard)
    mtpu.plot_designs(final_designs_meta)
    mtpu.plot_meta_losses(meta_losses)
    mtp.logger.info(f"Done.")


if __name__ == "__main__":
    main()
