from typing import Any, Callable, Union
import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner
from abc import abstractmethod

AxisSpec = Union[bool, Callable[[Any], bool]]


class AbstractBilevelOpt(AbstractMetaLearner):
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]
    name: str = "BLO"

    def __init__(
        self,
        base_model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        outer_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        inner_filter: PyTree[AxisSpec] = eqx.is_array,
        outer_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.base_model = base_model
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.outer_opt = eqxi.closure_to_pytree(outer_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.inner_filter = inner_filter
        self.outer_filter = outer_filter

    @abstractmethod
    def setup_inner_opt_params(self, outer_params, outer_static):
        raise NotImplementedError

    @abstractmethod
    def inner_opt_callback(self, inner_opt_state, dynamic_params):
        raise NotImplementedError

    def update(self,
               outer_params: PyTree,
               outer_static: PyTree,
               outer_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               inner_steps: int,
               *,
               use_ift: bool = False,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the outer_gradient
        (outer_loss, aux), outer_grad = self.outer_grad(
            outer_params,
            outer_static,
            train_batch,
            validation_batch,
            inner_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates, outer_opt_state = self.outer_opt.update(
            outer_grad, outer_opt_state
        )
        outer_params = eqx.apply_updates(outer_params, updates)
        metrics = aux.outer_metrics  # TODO: fix this
        return outer_params, outer_static, outer_opt_state, outer_loss, metrics


class BLOTuneInnerLR(AbstractBilevelOpt):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "TuneInnerLR"

    def setup_inner_opt_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        # This is not nice!!
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']
        # jax.debug.print("Lr is {x}", x=task_opt_state.hyperparams['learning_rate'])
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def inner_opt_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params


class test_BLO_IFT(AbstractBilevelOpt):
    """For testing purposes only.

    Assumes a particular structure of the model.
    See tests/test_IFT_grads.py for more details.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "testIFT"

    def setup_inner_opt_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        # Insert hyper-param value into inner model
        model = eqx.tree_at(lambda x: x.inner_model.a, model,
                            jnp.array([meta_params.hyper_model['a']]))
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        return task_params, task_static, task_opt_state, {}

    def inner_opt_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params


class BLOTO_TEST(AbstractBilevelOpt):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "tuneTO_test"

    def setup_inner_opt_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # a. Scale task_params with hyper-params
        task_params = jax.tree.map(lambda x: x*meta_params.hyper_model.init_scale,
                                   task_params)
        # b. Task opt learning rate
        task_opt_state = self.task_opt.init(task_params)
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model.inner_lr
        # c. Dynamic params of the task
        # dynamic_params = {'penalty': meta_params.hyper_model['simp_penalty'],
        #                   #   'delta_penalty': meta_params.hyper_model['init_simp_increment']
        #                   }
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def inner_opt_callback(self, task_opt_state, dynamic_params):
        # Update the penalty
        # dynamic_params['penalty'] += dynamic_params['delta_penalty']
        return task_opt_state, dynamic_params
