from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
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
    - Gradient checkpointing for memory efficiency
    - Flexible parameter filtering for adaptation
    """

    name: str = "MAML"
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]

    first_order: bool = False
    use_grad_checkpointing: bool = True

    def __init__(
        self,
        base_model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        outer_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        inner_filter: PyTree[AxisSpec] = eqx.is_array,
        outer_filter: PyTree[AxisSpec] = eqx.is_array,
        *,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
    ):
        self.base_model = base_model
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.outer_opt = eqxi.closure_to_pytree(outer_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.inner_filter = inner_filter
        self.outer_filter = outer_filter

        # MAML-specific settings
        self.first_order = first_order
        self.use_grad_checkpointing = use_grad_checkpointing

    def meta_loss(
        self,
        outer_params,
        outer_static,
        train_batch,
        validation_batch,
        inner_steps,
    ):  
        # Reconstruct the full model and partition for adaptation.
        model = eqx.combine(outer_params, outer_static)
        inner_params, inner_static = eqx.partition(model, self.inner_filter)

        _, _, _, _, meta_losses, metrics = self.adapt_and_evaluate(
            inner_params,
            inner_static,
            train_batch,
            validation_batch,
            inner_steps,
            self.first_order,
            self.use_grad_checkpointing,
        )

        meta_loss = jnp.mean(meta_losses, axis=0)

        return meta_loss, metrics

    def update(
        self,
        outer_params: PyTree,
        outer_static: PyTree,
        outer_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any,
        inner_steps: int,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            self.meta_loss, has_aux=True
        )(
            outer_params,
            outer_static,
            train_batch,
            validation_batch,
            inner_steps,
        )

        updates, outer_opt_state = self.outer_opt.update(
            meta_grad, outer_opt_state
        )
        outer_params = eqx.apply_updates(outer_params, updates)

        return outer_params, outer_static, outer_opt_state, meta_loss, metrics
