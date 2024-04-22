import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax

import metatopia as mtp
import metatopia.utils as mtpu
from metatopia.filters import get_hoyer_filter, get_cone_filter
from metatopia.learners import Reptile, MAML
from typing import Callable, Sequence, NamedTuple, List, Tuple
import optax
import optimistix as optx
from functools import partial, reduce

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
    learner_cfg = mtp.LearnerConfig(**cfg_dict["learner"])

    return to_cfg, learner_cfg


class DesignModel(eqx.Module):
    """
    Filters should be functions that take rho and return rho.
    """
    base_model: eqx.Module
    domain_shape: Tuple[int, int]
    filters: List[Callable]

    def apply_filters(self, rho, sample):
        return reduce(lambda r, f: f(r, sample), self.filters, rho)

    def __call__(self, input, sample):

        rho = jax.vmap(self.base_model)(input)
        filtered = self.apply_filters(rho, sample)
        return filtered.reshape(self.domain_shape)


def concatenate_input(coords, sample, domain_shape):

    def node_to_grid_space(node):
        Nx, Ny = domain_shape
        return node * 2 / jnp.array([Nx, Ny]) - 1

    nodes = node_to_grid_space(sample.sampled_nodes)
    nodes = jnp.tile(nodes.ravel(), (coords.shape[0], 1))

    return jnp.concatenate([coords, nodes], axis=-1)


###############################################################################
# Main
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    to_cfg, learner_cfg = build_configs(cfg)
    model_key, data_key, val_key = jr.split(jr.PRNGKey(cfg.experiment.key), 3)

    inner_opt = optax.adam(learner_cfg.inner_lr, eps_root=1e-8)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    domain_shape = (to_cfg.Nx, to_cfg.Ny)

    # [NOTE] The target_vf is set to 0.1 here!!
    task_generator_fn = mtp.dataset.get_2D_problem_generator_fn(
        domain_shape=domain_shape,
        p_edge=100.0,
        min_distance=20,
        target_vf=0.1)

    siren = mtp.models.get_siren_model(in_features=2 + 2 * 3,
                                       hidden_features=256,
                                       hidden_layers=4,
                                       out_features=1,
                                       outermost_linear=True,
                                       omega_0=30.0,
                                       key=model_key)
    filters = [
        lambda rho, _: 10.0 * rho,  # Boosting the values before filtering
        get_cone_filter(domain_shape, r_min=to_cfg.r_min),
        get_hoyer_filter(),
    ]

    solver = mtp.solver.setup_solver_cvxopt(to_cfg)
    coords = mtpu.get_grid_coords(domain_shape)

    design_model = DesignModel(base_model=siren,
                               domain_shape=domain_shape,
                               filters=filters)

    init_params, static = eqx.partition(design_model, eqx.is_inexact_array)

    def preprocess_sample(sample) -> mtp.Problem:
        model = eqx.combine(init_params, static)
        input = concatenate_input(coords, sample, domain_shape)
        ref_design = model(input, sample)

        reference_compliance = solver(ref_design, sample)
        get_leaf = lambda t: t.reference_compliance
        return eqx.tree_at(get_leaf,
                           sample,
                           reference_compliance,
                           is_leaf=lambda x: x is None)

    def design_loss(params, static, sample):
        model = eqx.combine(params, static)
        input = concatenate_input(coords, sample, domain_shape)
        rho = model(input, sample)

        compliance = solver(rho, sample) / sample.reference_compliance
        loss = compliance
        volume = jnp.mean(rho)
        results = Result(compliance=compliance, volume=volume)
        return loss, results

    inner_loss = outer_loss = design_loss

    def select_learner(learner_name):
        if learner_name == "MAML":
            return MAML
        elif learner_name == "Reptile":
            return Reptile
        else:
            raise ValueError(f"Unknown learner: {learner_name}")

    algo_name = cfg.experiment.algorithm
    learner_algo = select_learner(algo_name)
    learner = learner_algo(params=init_params,
                           static=static,
                           inner_loss_fn=inner_loss,
                           outer_loss_fn=outer_loss,
                           inner_opt=inner_opt,
                           task_generator_fn=task_generator_fn,
                           meta_opt=meta_opt,
                           learner_cfg=learner_cfg,
                           preprocess_sample_fn=preprocess_sample,
                           log_every_n=1)

    ###################################################################
    # Training
    ###################################################################
    mtp.logger.info(
        f"Starting a {algo_name} meta-training loop with {learner_cfg.outer_steps} outer "
        f"and {learner_cfg.inner_steps} inner steps.")

    t0 = time.time()
    meta_params, meta_losses, metrics = learner(data_key)
    elapsed = time.time() - t0

    mtp.logger.info(f"Meta-training completed in {elapsed:.3f} seconds.")
    n_solves = learner_cfg.outer_steps * (learner_cfg.inner_steps +
                                          1) * learner_cfg.batch_size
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
    validation_batch_size = 5
    validation_steps = learner_cfg.inner_steps

    # Get new (in-distribution) designs and adapt them
    validation_batch, _ = task_generator_fn(batch_size=validation_batch_size,
                                            key=val_key)

    # Get the adapted parameters
    adapted_params_meta, meta_results = learner.multi_task_rollout(
        meta_params, validation_batch, validation_steps)
    adapted_params_standard, standard_results = learner.multi_task_rollout(
        init_params, validation_batch, validation_steps)

    @partial(jax.vmap, in_axes=(0, None, 0))
    def multi_generate_design(params, static, sample):
        model = eqx.combine(params, static)
        input = concatenate_input(coords, sample, domain_shape)
        return model(input, sample)

    final_designs_meta = multi_generate_design(adapted_params_meta, static,
                                               validation_batch)
    final_designs_standard = multi_generate_design(adapted_params_standard,
                                                   static, validation_batch)

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Validation completed in {elapsed:.3f} seconds.")

    # Plot validation designs
    compliances_meta = meta_results.compliance[:, -1]
    compliances_standard = standard_results.compliance[:, -1]

    avg_loss_meta = jnp.mean(compliances_meta)
    avg_loss_std = jnp.mean(compliances_standard)

    mtp.logger.info(f"Average loss (validation set):"
                    f" {algo_name}: {avg_loss_meta:.5f},"
                    f" Standard: {avg_loss_std:.5f}")

    mtpu.plot_validation_designs(final_designs_standard, final_designs_meta,
                                 compliances_standard, compliances_meta,
                                 validation_batch)

    if learner_cfg.outer_steps > 0:
        mtpu.plot_meta_losses(meta_losses)

    mtp.logger.info(f"Done.")


if __name__ == "__main__":
    main()
