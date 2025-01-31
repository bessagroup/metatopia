"""Run bilevel optimization for topology optimization.

Consider neural TO as a single task.
Thus, it is unconstrained.

Exp 0 : Tune "p", "delta_p", inner_lr, inner_model_init_scale
    - Inner loss = compliance c
    - Outer loss = c@p=1 + discreteness measure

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
from collections import namedtuple
import optax
from metatopia.learners import AUTODIFF_IFT_INV_HESS_FNS

# jax.config.update("jax_debug_nans", True)
# jax.config.update("jax_disable_jit", True)
jax.config.update("jax_enable_x64", True)

optimizer_dict = {
    "adam": optax.adam,
    "sgd": optax.sgd,
    "rmsprop": optax.rmsprop,
}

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
# Training
###############################################################################


def run_meta_training(
    meta_learner,
    meta_steps,
    task_steps,
    log_every_n,
    train_iterator_fn,
    use_ift=False,
    vec_invHess_fn=None,
    **ad_kwargs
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
        use_ift=use_ift,
        vec_invHess_fn=vec_invHess_fn,
        **ad_kwargs
    )

    return meta_learner, meta_learned_model, meta_losses, metrics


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
    solver = mtp.solver.setup_solver_cvx_opt_ad_wrapped(cfg.top_opt,
                                                        cfg.top_opt.with_jvp)
    design_parameterisation = get_design_parameterisation(cfg)
    sample = instantiate(cfg.problem)

    def task_loss_fn(params, static, sample, dynamic_params):
        """Task loss function."""
        del dynamic_params
        # penalty = dynamic_params["penalty"]
        rho = design_parameterisation(coords, sample, params, static)
        # compliance = jnp.sum(rho**2)
        compliance = solver(rho, sample, 3.0)
        loss = compliance
        return loss, None

    def outer_loss_fn(params, static, sample, dynamic_params, meta_params):
        """Outer loss function."""
        del meta_params
        return task_loss_fn(params, static, sample, dynamic_params)

    # Inner and Outer models
    inner_model = eqx.nn.MLP(
        in_size=2,
        width_size=5,
        depth=1,
        out_size=1,
        activation=jnp.tanh,
        key=jax.random.PRNGKey(0),
    )
    # instantiate(cfg.base_model)
    hyper_model = {k: jnp.array(v) for k, v in cfg.hyper_params.items()}
    hyper_model = namedtuple("x", hyper_model.keys())(*hyper_model.values())
    base_model = BilevelContainerModel(
        inner_model=inner_model, hyper_model=hyper_model)
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    def mock_iterator_fn(batch_size):
        return MockTaskIterator(sample=sample)

    meta_learner_partial = instantiate(cfg.meta_learner)
    # Get the task optimizer
    task_opt = optax.inject_hyperparams(
        optimizer_dict[cfg.task_opt])(
        learning_rate=cfg.hyper_params['inner_lr'])
    meta_learner = meta_learner_partial(
        base_model=base_model,
        meta_loss_fn=outer_loss_fn,
        task_loss_fn=task_loss_fn,
        task_filter=task_filter,
        meta_filter=meta_filter,
        task_opt=task_opt,)

    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")
    use_ift = cfg.autodiff_args.use_IFT
    vec_invHess_fn = AUTODIFF_IFT_INV_HESS_FNS[
        cfg.autodiff_args.vec_invHess_fn]
    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, _ = run_meta_training(
        meta_learner, train_iterator_fn=mock_iterator_fn,
        vec_invHess_fn=vec_invHess_fn,
        use_ift=use_ift, **cfg.autodiff_args.kwargs, **cfg.meta_train
    )
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")


if __name__ == "__main__":
    main()
