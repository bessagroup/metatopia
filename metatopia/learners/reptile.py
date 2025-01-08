from typing import Any, Callable, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax
from jaxtyping import PyTree

from .base_learner import AbstractMetaLearner, AxisSpec, OuterMetrics


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    name: str = "Reptile"
    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]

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

        if inner_filter != eqx.is_array or outer_filter != eqx.is_array:
            import warnings
            warnings.warn(
                "Reptile uses eqx.is_array for both inner and outer filters "
                "regardless of the provided filter values. The provided filters "
                "will be ignored.",
                UserWarning
            )

        self.inner_filter = eqx.is_array
        self.outer_filter = eqx.is_array

    def meta_loss_value_and_grad(
        self, params, static, train_batch, inner_steps
    ) -> Tuple[Tuple[jax.Array, OuterMetrics], PyTree]:
        (
            adapted_params,
            _,
            _,
            _,
            meta_losses,
            outer_metrics,
        ) = self.adapt_and_evaluate(
            params, static, train_batch, train_batch, inner_steps
        )

        adapted_params = jt.map(lambda x: x.mean(axis=0), adapted_params)
        meta_grad = jt.map(jnp.subtract, params, adapted_params)
        meta_loss = jnp.mean(meta_losses)

        return (meta_loss, outer_metrics), meta_grad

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
        Returns an updated outer learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = self.meta_loss_value_and_grad(
            outer_params,
            outer_static,
            train_batch,
            inner_steps,
        )

        updates, outer_opt_state = self.outer_opt.update(
            meta_grad, outer_opt_state
        )
        outer_params = eqx.apply_updates(outer_params, updates)
        return outer_params, outer_static, outer_opt_state, meta_loss, metrics
