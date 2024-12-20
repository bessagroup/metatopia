"""Run bilevel optimization for topology optimization.

Consider neural TO as a single task.
Thus, it is unconstrained.

Exp 1. Tune "p" and "beta"
    - Inner loss = compliance c
    - Outer loss = c@p=1 + discreteness measure + vol frac violation


"""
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
from metatopia.models import get_design_parameterisation
from omegaconf import DictConfig
from plot import create_topology_animation
from utils import discreteness_measure

jax.config.update("jax_disable_jit", True)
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


class BilevelContainerModel(eqx.Module):
    """
    A container for the inner model and the hyper model.
    """

    inner_model: eqx.Module
    hyper_model: dict

    def __init__(
            self,
            inner_model: eqx.Module,
            hyper_model: dict = None):
        self.inner_model = inner_model
        self.hyper_model = hyper_model

    @property
    def params(self):
        return self.inner_model.params  # TODO: This is not correct

    @property
    def hyper_params(self):
        return self.hyper_model

    def __call__(self, x):
        return self.inner_model(x)


###############################################################################
# Main script
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtp.utils.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvxopt_test(cfg.top_opt)
    design_parameterisation = get_design_parameterisation(cfg)
    sample = instantiate(cfg.problem)

    def loss_fn(params, static, sample, penalty):
        """Task loss function.

        Calculates compliance and normalizes it by the reference compliance.
        """
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample, penalty)
        loss = compliance  # / sample["reference_compliance"]
        return loss, {"rho": rho, "compliance": compliance}

    def outer_loss_fn(params, static, sample):
        """Outer loss function.

        Calculates compliance and normalizes it by the reference compliance.
        """
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample)
        loss = compliance / sample["reference_compliance"]
        return loss, {"rho": rho, "compliance": compliance}

    # Inner and Outer models
    inner_model = instantiate(cfg.base_model)
    hyper_model = {k: jnp.array(v) for k, v in cfg.hyper_params.items()}
    base_model = BilevelContainerModel(
        inner_model=inner_model, hyper_model=hyper_model)
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    # Calculate the reference compliance
    reference_compliance = solver(
        jnp.ones(domain_shape) * sample["target_vf"], sample, 3.0)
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
