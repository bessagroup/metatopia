"""Bilevel optimization.


Todo:
- [] Model serialization
"""
from typing import Any, Callable, Union
import equinox as eqx
import equinox.internal as eqxi
import jax.flatten_util
import jax.numpy as jnp
import optax
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner
from abc import abstractmethod
from collections import namedtuple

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
        outer_grad_fn = self.outer_grad  # eqx.filter_jit(self.outer_grad)
        (outer_loss, aux), outer_grad = outer_grad_fn(
            outer_params,
            outer_static,
            train_batch,
            validation_batch,
            inner_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)

        def value_fn(params):
            return self.perform_outer_forward_pass(params,
                                                   outer_static,
                                                   train_batch,
                                                   validation_batch,
                                                   inner_steps)[0].sum()

        updates, outer_opt_state = self.outer_opt.update(
            outer_grad, outer_opt_state, outer_params,
            grad=outer_grad,
            value=outer_loss,
            value_fn=value_fn)
        outer_params = eqx.apply_updates(outer_params, updates)
        aux = aux._replace(outer_grad=outer_grad.hyper_model)
        return outer_params, outer_static, outer_opt_state, outer_loss, aux

    # Helper functions
    @property
    def outer_param_keys(self):
        return self.base_model.hyper_model._fields

    # @property
    # def outer_norm(self)


class BilevelContainerModel(eqx.Module):
    """
    A container for the inner model and the hyper model.
    """

    inner_model: eqx.Module
    hyper_model: namedtuple

    def __init__(
            self,
            inner_model: eqx.Module,
            hyper_params: dict = None):
        self.inner_model = inner_model
        # Convert to jnp arrays
        hyper_model = {k: jnp.array(v) for k, v in hyper_params.items()}
        # convert to NamedTuple and store
        self.hyper_model = namedtuple(
            "x", hyper_model.keys())(*hyper_model.values())

    # @property
    # def flat_params_and_skeleton(self):
    #     return jax.flatten_util.ravel_pytree(self.inner_model)

    def __call__(self, x):
        return self.inner_model(x)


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


class BLOTO_TEST(AbstractBilevelOpt):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]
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
        dynamic_params = {'penalty': outer_params.hyper_model.simp_penalty,  # ['simp_penalty'],
                          'delta_penalty': outer_params.hyper_model.init_simp_increment
                          }
        # dynamic_params = {}
        return inner_params, inner_static, inner_opt_state, dynamic_params

    def inner_opt_callback(self, inner_opt_state, dynamic_params):
        # Update the penalty
        dynamic_params['penalty'] += dynamic_params['delta_penalty']
        return inner_opt_state, dynamic_params


class BLOTO_MBB_2D(AbstractBilevelOpt):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]
    name: str = "mbb_2d"

    def setup_inner_opt_params(self, outer_params, outer_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(outer_params, outer_static)  # Current model
        inner_params, inner_static = eqx.partition(model, self.inner_filter)
        inner_opt_state = self.inner_opt.init(inner_params)

        # c. Dynamic params of the inner
        dynamic_params = {'penalty': outer_params.hyper_model.simp_penalty,
                          'beta': outer_params.hyper_model.projection_beta
                          }
        return inner_params, inner_static, inner_opt_state, dynamic_params

    def inner_opt_callback(self, inner_opt_state, dynamic_params):
        return inner_opt_state, dynamic_params

    # @staticmethod
    # def save(object: AbstractBilevelOpt, path: str) -> str:
    #     ...

    # @classmethod
    # def load(cls, path: str) -> AbstractBilevelOpt:
    #     _path = Path(path)

    #     ...
    #     return cls(...)
