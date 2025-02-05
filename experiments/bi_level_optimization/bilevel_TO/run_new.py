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
import hydra
import time
import jax
import jax.numpy as jnp
import metatopia as mtp
from hydra.utils import instantiate
from omegaconf import DictConfig
from collections import namedtuple
import equinox as eqx
import optax
from metatopia.learners import AUTODIFF_IFT_INV_HESS_FNS

from utils import (MockTaskIterator, run_meta_training,
                   get_design_parameterisation, discreteness_measure)
from metatopia.learners.bilevel import BilevelContainerModel

jax.config.update("jax_enable_x64", True)
# debug nans
# jax.config.update("jax_debug_nans", True)
# disable jit
# jax.config.update("jax_disable_jit", True)

optimizer_dict = {
    "adam": optax.adam,
    "sgd": optax.sgd,
    "rmsprop": optax.rmsprop,
}


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(cfg: DictConfig) -> None:
    # Topology optimization setup
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtp.utils.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvx_opt_ad_wrapped(cfg.top_opt,
                                                        cfg.top_opt.with_jvp)
    design_parameterisation = get_design_parameterisation(
        domain_shape, cfg.top_opt.r_min)
    sample = instantiate(cfg.problem)

    def inner_loss_fn(params, static, sample, dynamic_params):
        """Task loss function."""
        penalty = dynamic_params["penalty"]
        # penalty = 3.0
        rho = design_parameterisation(coords, sample, params, static)
        compliance = solver(rho, sample, penalty)
        # compliance = jnp.sum(rho**2)
        return compliance, {"penalty": penalty, "design": rho}

    def outer_loss_fn(params, static, sample, dynamic_params, meta_params):
        """Outer loss function."""
        del meta_params, dynamic_params
        rho = design_parameterisation(coords, sample, params, static)
        comp_p_1 = solver(rho, sample, 1.0)
        # comp_p_1 = jnp.sum(rho**2)
        disc_measure = discreteness_measure(rho)
        loss = comp_p_1 + disc_measure
        return loss, {"comp_p_1": comp_p_1, "disc_measure": disc_measure}

    # Inner and Outer models
    inner_model = eqx.nn.MLP(
        in_size=2,
        width_size=50,
        depth=2,
        out_size=1,
        activation=jnp.tanh,
        key=jax.random.PRNGKey(0),
        final_activation=jax.nn.sigmoid,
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
        outer_loss_fn=outer_loss_fn,
        inner_loss_fn=inner_loss_fn,
        inner_filter=task_filter,
        outer_filter=meta_filter,
        inner_opt=task_opt,)

    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")

    # Hyper-gradient estimation args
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
