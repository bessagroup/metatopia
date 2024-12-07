from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

from .base_learner import AbstractMetaLearner

import jax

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

    def meta_loss(
        self,
        meta_params,
        meta_static,
        train_batch,
        validation_batch,
        task_steps,
    ):
        _, _, _, _, meta_losses, metrics = self.adapt_and_evaluate(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            self.first_order,
            self.use_grad_checkpointing,
        )

        meta_loss = jnp.mean(meta_losses, axis=0)

        return meta_loss, metrics

    def update(
        self,
        meta_params: PyTree,
        meta_static: PyTree,
        meta_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any,
        task_steps: int,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            self.meta_loss, has_aux=True
        )(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
        )


        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)

        return meta_params, meta_static, meta_opt_state, meta_loss, metrics
