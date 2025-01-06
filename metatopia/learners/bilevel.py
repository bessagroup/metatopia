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
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "BLO"

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

    @abstractmethod
    def configure_task_with_meta_params(self, meta_params, meta_static):
        raise NotImplementedError

    @abstractmethod
    def task_callback(self, task_opt_state, dynamic_params):
        raise NotImplementedError

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               meta_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               *,
               use_ift: bool = False,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics


class BLOTuneInnerLR(AbstractMetaLearner):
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

    def configure_task_with_meta_params(self, meta_params, meta_static):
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

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params


class test_BLO_IFT(AbstractMetaLearner):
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

    def configure_task_with_meta_params(self, meta_params, meta_static):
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

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params


class BLOTO_TEST(AbstractMetaLearner):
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

    def configure_task_with_meta_params(self, meta_params, meta_static):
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

    def task_callback(self, task_opt_state, dynamic_params):
        # Update the penalty
        # dynamic_params['penalty'] += dynamic_params['delta_penalty']
        return task_opt_state, dynamic_params
