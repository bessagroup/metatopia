from typing import Any, Callable, Union, Tuple, Dict

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

from .base_learner import AbstractMetaLearner


AxisSpec = Union[bool, Callable[[Any], bool]]


class MAML(AbstractMetaLearner):
    """Model-Agnostic Meta-Learning (MAML) implementation.

    Reference: https://arxiv.org/abs/1703.03400

    This implementation supports:
    - First-order and full MAML
    - Multi-step adaptation loss
    - Gradient checkpointing for memory efficiency
    - Flexible parameter filtering for adaptation
    """

    name: str = "MAML"
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]

    first_order: bool = False
    use_grad_checkpointing: bool = True

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
        *,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

        # MAML-specific settings
        self.first_order = first_order
        self.use_grad_checkpointing = use_grad_checkpointing

    def configure_task_with_meta_params(self,
                                        meta_params: PyTree,
                                        meta_static: PyTree
                                        ) -> Tuple[PyTree, PyTree,
                                                   optax.OptState,
                                                   Dict]:
        model = eqx.combine(meta_params, meta_static)
        task_params, task_static = eqx.partition(model, self.task_filter)
        task_opt_state = self.task_opt.init(task_params)
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               meta_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               use_ift: bool = False,
               **other_ad_kwargs):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            **other_ad_kwargs
        )
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics
