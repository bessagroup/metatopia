from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner


AxisSpec = Union[bool, Callable[[Any], bool]]


class BiLevelOpt(AbstractMetaLearner):
    """For Bilevel optimization using hyper-gradients
    """
    name: str = "bilevel_opt"
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    # Specifications for Hypergradient estimation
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

        # Specific settings
        self.first_order = first_order
        self.use_grad_checkpointing = use_grad_checkpointing

    def outer_loss(
        self,
        meta_params,
        meta_static,
        train_batch,
        task_steps,
    ):
        """Outer loss for bilevel optimization
        """
        # A. Transfer knowledge from outer to inner loop
        task_params, task_static, task_opt_state = self.outer_to_inner_interface(
            meta_params, meta_static
        )
        # B. Perform inner loop optimization
        _, task_losses, task_metrics = self.adapt(
            task_params,
            task_static,
            train_batch,
            task_steps,
            task_opt_state,
            self.first_order,
            self.use_grad_checkpointing,
        )
        # jax.debug.print("Task losses are {x}", x=task_losses)
        meta_loss = task_losses[0, -1].astype(float)  # Last loss in inner loop

        # task_metric = meta_params.hyper_model['inner_lr']
        return meta_loss, task_metrics
    
    def outer_to_inner_interface(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        # Transfer knowledge
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']  # This is not nice!!
        # jax.debug.print("Lr is {x}", x=task_opt_state.hyperparams['learning_rate'])
        return task_params, task_static, task_opt_state


    def update(
        self,
        meta_params: PyTree,
        meta_static: PyTree,
        meta_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any = None,
        task_steps: int = 10,
    ):
        """
        Returns an updated meta learner state.

        Outer level optimization.
        """
        del validation_batch  # Unused

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            self.outer_loss, has_aux=True
        )(
            meta_params,
            meta_static,
            train_batch,
            task_steps,
        )

        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)

        return meta_params, meta_static, meta_opt_state, meta_loss, metrics
