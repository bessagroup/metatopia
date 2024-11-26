from typing import Any, Callable, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import (
    tree_add_scalar_mul,
    tree_mean,
)

from .base_learner import (
    AbstractMetaLearner,
    AxisSpec,
    MetaMetrics,
)


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    name: str = "Reptile"
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec],
        meta_filter: PyTree[AxisSpec],
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn

        vanilla_filter = jt.map(eqx.is_array, base_model)

        if not (
            eqx.tree_equal(task_filter, vanilla_filter)
            and eqx.tree_equal(meta_filter, vanilla_filter)
        ):
            mtp.logger.warning(
                "Reptile only supports custom parameter filters. "
                "Use MAML if you need parameter filtering capabilities."
            )

        self.task_filter = task_filter
        self.meta_filter = meta_filter

    def meta_loss_value_and_grad(
        self, params, static, train_batch, validation_batch, task_steps
    ) -> Tuple[Tuple[jax.Array, MetaMetrics], PyTree]:
        (
            adapted_params,
            _,
            _,
            _,
            meta_losses,
            meta_metrics,
        ) = self.adapt_and_evaluate(
            params, static, train_batch, validation_batch, task_steps
        )

        adapted_params = tree_mean(adapted_params)
        meta_grad = tree_add_scalar_mul(params, -1, adapted_params)

        meta_loss = jnp.mean(meta_losses)

        return (meta_loss, meta_metrics), meta_grad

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

        (meta_loss, metrics), meta_grad = self.meta_loss_value_and_grad(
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
