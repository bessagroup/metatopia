import time
from typing import Callable

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import metatopia.learners as mtpl
from hydra.utils import instantiate
from metatopia.dataset import AbstractTaskIterator
from metatopia.filters import get_cone_filter, get_hoyer_filter
from omegaconf import DictConfig
from plot import create_topology_animation


jax.config.update("jax_enable_x64", True)

###############################################################################
# Data iterators
###############################################################################
class MockTaskIterator(AbstractTaskIterator):
    generator_fn: Callable
    batch_size: int
    key: jax.random.PRNGKey

    def __init__(self, sample):
        self.batch_size = 1
        self.key = jr.PRNGKey(0)
        sample = jt.map(lambda x: jnp.expand_dims(x, axis=0), sample)
        self.generator_fn = lambda batch_size, key: sample


###############################################################################
# Traning
###############################################################################


def run_meta_training(
    meta_learner,
    meta_steps,
    task_steps,
    log_every_n,
    train_iterator_fn,
):

    # Note: we are using the same sample for all tasks
    meta_learned_model, meta_losses, metrics = mtpl.meta_learn(
        meta_learner=meta_learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=train_iterator_fn,
        batch_size=1,
        meta_steps=meta_steps,
        task_steps=task_steps,
        log_every_n=log_every_n,
    )

    return meta_learner, meta_learned_model, meta_losses, metrics


###############################################################################
# Validation
###############################################################################
def run_meta_testing(
    meta_learner,
    base_model,
    meta_learned_model,
    meta_test_batch,
    task_steps,
):

    mtp.logger.info(f"Running meta-testing with {task_steps} steps.")

    def adapt_model(model):
        params, static = eqx.partition(model, meta_learner.task_filter)
        return meta_learner.adapt(params, static, meta_test_batch, task_steps)

    adapted_params_mtl, losses_mtl, metrics_mtl = adapt_model(
        meta_learned_model
    )
    adapted_params_std, losses_std, metrics_std = adapt_model(base_model)

    final_loss_mtl = losses_mtl[:, -1].item()
    final_loss_std = losses_std[:, -1].item()

    mtp.logger.info(f"Standard model loss: {final_loss_std:.3f}")
    mtp.logger.info(f"Meta-learned model loss: {final_loss_mtl:.3f}")

    return (adapted_params_mtl, adapted_params_std, metrics_mtl, metrics_std)


###############################################################################
# Main script
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtp.utils.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)

    # Reparameterization model
    base_model = instantiate(cfg.base_model)

    density_filter = get_cone_filter(
        domain_shape, filter_radius=cfg.top_opt.filter_radius
    )
    hoyer_filter = get_hoyer_filter()

    def design_parameterisation(input, sample, params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho, sample)  # Volume preserving
        rho = hoyer_filter(rho, sample)  # Enforce volume

        return rho.reshape(domain_shape)
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model
    )

    def loss_fn(params, static, sample):
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample)
        loss = compliance / sample["reference_compliance"]
        return loss, {"rho": rho, "compliance": compliance}

    sample = instantiate(cfg.problem)

    # Calculate the reference compliance
    reference_compliance = solver(
        jnp.ones(domain_shape) * sample["target_vf"], sample
    )
    sample["reference_compliance"] = reference_compliance

    def mock_iterator_fn(batch_size):
        return MockTaskIterator(sample=sample)

    meta_learner_partial = instantiate(cfg.meta_learner)
    meta_learner = meta_learner_partial(
        base_model=base_model,
        meta_loss_fn=loss_fn,
        task_loss_fn=loss_fn,
        task_filter=task_filter,
        meta_filter=meta_filter,
    )

    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")
    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, _ = run_meta_training(
        meta_learner, train_iterator_fn=mock_iterator_fn, **cfg.meta_train
    )
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    test_batch = mtp.dataset.get_next(mock_iterator_fn(1))

    t0 = time.time()

    adapted_params_mtl, adapted_params_std, metrics_mtl, metrics_std = (
        run_meta_testing(
            meta_learner,
            base_model,
            meta_learned_model,
            meta_test_batch=test_batch,
            **cfg.meta_test,
        )
    )

    print("Final latent vector:", adapted_params_mtl.latent_vector)

    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Testing completed in {elapsed:.3f} seconds.")

    ####################################################################
    # Create animation

    save_path = "experiments/single_task_mtl_for_to/animations"

    create_topology_animation(
        rhos_mtl=metrics_mtl["rho"].squeeze(),
        losses_mtl=metrics_mtl["compliance"].squeeze(),
        rhos_std=metrics_std["rho"].squeeze(),
        losses_std=metrics_std["compliance"].squeeze(),
        meta_losses=meta_losses,
        domain_shape=domain_shape,
        save_path=save_path,
    )


if __name__ == "__main__":
    main()
