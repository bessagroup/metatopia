from metatopia.learners.bilevel import AbstractBilevelOpt
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,)
import metatopia as mtp
import equinox as eqx
import jax.flatten_util
from omegaconf import DictConfig
import hydra
from hydra.utils import instantiate
import jax
import jax.numpy as jnp
from typing import Callable, Any
from collections import namedtuple
import optax
import equinox.internal as eqxi
from jax.test_util import check_grads
from functools import partial

jax.config.update("jax_enable_x64", True)

# local


class BLOTO_TEST(AbstractBilevelOpt):
    """Bilevel optimization for tuning inner learning rate."""
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: Any
    outer_filter: Any
    name: str = "tuneTO_test"

    def setup_inner_opt_params(self, outer_params, outer_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(outer_params, outer_static)  # Current model
        inner_params, inner_static = eqx.partition(model, self.inner_filter)
        # a. Scale inner_params with hyper-params
        inner_params = jax.tree.map(lambda x: x*outer_params.hyper_model.init_scale,
                                    inner_params)
        # b. Inner opt learning rate
        inner_opt_state = self.inner_opt.init(inner_params)
        inner_opt_state.hyperparams['learning_rate'] = outer_params.hyper_model.inner_lr
        # c. Dynamic params of the inner
        dynamic_params = {}
        return inner_params, inner_static, inner_opt_state, dynamic_params

    def inner_opt_callback(self, inner_opt_state, dynamic_params):
        return inner_opt_state, dynamic_params


def get_design_parameterisation(cfg):
    """
    Returns the mapping from decision variables to the design space.
    """
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, cfg.top_opt.r_min)
    hoyer_filter = get_hoyer_filter()

    def design_parameterisation(input, sample, params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho, sample)  # Volume preserving
        rho = hoyer_filter(rho, sample)  # Enforce volume

        return rho.reshape(domain_shape)

    return design_parameterisation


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


@hydra.main(version_base=None, config_path="conf", config_name="conf_min")
def main(cfg: DictConfig):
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

    # Inner and outer models
    inner_model = instantiate(cfg.model)
    # eqx.nn.MLP(
    #     in_size=2,
    #     width_size=5,
    #     depth=1,
    #     out_size=1,
    #     activation=jnp.tanh,
    #     key=jax.random.PRNGKey(0),
    # )
    hyper_model = {k: jnp.array(v) for k, v in cfg.hyper_params.items()}
    # make a named tuple from dict
    hyper_model = namedtuple("x", hyper_model.keys())(*hyper_model.values())
    base_model = BilevelContainerModel(
        inner_model=inner_model, hyper_model=hyper_model)
    task_filter, meta_filter = mtp.learners.get_filters(
        name="bilevel_igor", model=base_model)
    # Meta-learner
    task_opt = optax.inject_hyperparams(
        optax.adam)(
        learning_rate=cfg.hyper_params['inner_lr'])
    meta_learner = BLOTO_TEST(
        base_model=base_model,
        outer_loss_fn=outer_loss_fn,
        inner_loss_fn=task_loss_fn,
        inner_filter=task_filter,
        outer_filter=meta_filter,
        inner_opt=task_opt,
        outer_opt=optax.adam(learning_rate=1e-3))
    samples = jax.tree.map(
        lambda x: jnp.expand_dims(x, axis=0), sample)

    # Test the different parts of the meta-learner
    meta_params, meta_static = eqx.partition(
        meta_learner.base_model, meta_learner.outer_filter)

    def mock_meta_to_task(meta_params, meta_static):
        task_params, task_static, task_opt_state, dynamic_params = meta_learner.setup_inner_opt_params(
            meta_params, meta_static)
        # perform a task update
        task_val, task_grad = eqx.filter_value_and_grad(
            task_loss_fn, has_aux=True)(task_params, task_static, sample, dynamic_params)
        task_updates, task_opt_state = task_opt.update(
            task_grad, task_opt_state)
        task_params = eqx.apply_updates(task_params, task_updates)
        flat_task_params = jax.flatten_util.ravel_pytree(task_params)[0]
        return jnp.sum(flat_task_params**2)

    # Check the gradients
    partial_mock_meta_to_task = partial(
        mock_meta_to_task, meta_static=meta_static)
    check_grads(partial_mock_meta_to_task, (meta_params, ),
                order=1, modes=["fwd", "bwd"], rtol=1e-4)
    print("# First check done")

    def mock_meta_to_adapted_params(meta_params, meta_static):
        task_params, task_static, task_opt_state, dynamic_params = meta_learner.setup_inner_opt_params(
            meta_params, meta_static)
        adapted_params, *_ = meta_learner.adapt(
            task_params, task_static, samples, 5, task_opt_state, dynamic_params)
        flat_adapted_params = jax.flatten_util.ravel_pytree(adapted_params)[0]
        return jnp.sum(flat_adapted_params**2)

    # Check the gradients
    partial_mock_meta_to_adapted_params = partial(
        mock_meta_to_adapted_params, meta_static=meta_static)
    check_grads(partial_mock_meta_to_adapted_params, (meta_params, ),
                order=1, modes=["bwd"], rtol=1e-5)
    print("# Second check done")

    # def mock_meta_grad(meta_params, meta_static):
    #     task_params, task_static, task_opt_state, dynamic_params = meta_learner.setup_inner_opt_params(
    #         meta_params, meta_static)
    #     adapted_params, *_ = meta_learner.adapt(
    #         task_params, task_static, samples, 5, task_opt_state, dynamic_params)
    #     vmapped_meta_loss_fn = eqx.filter_vmap(
    #         outer_loss_fn, in_axes=(0, None, 0, None, None))
    #     meta_losses, _ = vmapped_meta_loss_fn(
    #         adapted_params, task_static, samples, dynamic_params,
    #         meta_params)
    #     return jnp.sum(meta_losses)

    # # Check the gradients
    # partial_mock_meta_grad = partial(
    #     mock_meta_grad, meta_static=meta_static)
    # check_grads(partial_mock_meta_grad, (meta_params, ),
    #             order=2, modes=["bwd"], rtol=1e-5)
    # val, grad = eqx.filter_value_and_grad(
    #     mock_meta_grad, has_aux=False)(meta_params, meta_static)
    # print("# Third check done")


if __name__ == "__main__":
    main()
