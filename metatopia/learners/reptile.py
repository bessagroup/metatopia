from typing import Any, Callable, Tuple, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import (
    tree_add_scalar_mul,
    tree_mean,
)

from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)


AxisSpec = Union[bool, Callable[[Any], bool]]


class _ReptileState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: optax.OptState


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    name: str = "Reptile"
    model: eqx.Module
    cfg: Any
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    context_filter: PyTree[AxisSpec]
    shared_filter: PyTree[AxisSpec]

    init_hparams: PyTree

    def __init__(
        self,
        model: eqx.Module,
        cfg,
        inner_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        context_filter: PyTree[AxisSpec] = eqx.is_array,
        shared_filter: PyTree[AxisSpec] = eqx.is_array,
        init_hparams: PyTree = None,
    ):
        self.model = model
        self.cfg = cfg

        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

        self.context_filter = context_filter
        self.shared_filter = shared_filter

        if self.context_filter is not None:
            mtp.logger.warning(
                "Note that Reptile meta-update rule is not "
                "compatible with ANIL or CAVIA context filters."
            )

        self.init_hparams = init_hparams

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return _ReptileState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def outer_loss_value_and_grad(
        self, params, static, hparams, train_batch, validation_batch, steps
    ):
        (
            (adapted_params, adapted_static),
            adapted_hparams,
            (_, outer_losses),
            (_, outer_metrics),
        ) = self.adapt_and_evaluate(
            params,
            static,
            hparams,
            train_batch,
            train_batch,
            steps,
        )

        model = eqx.combine(adapted_params, adapted_static)

        adapted_params, adapted_static = eqx.partition(
            model, self.shared_filter
        )

        adapted_params = tree_mean(adapted_params)
        meta_grad = tree_add_scalar_mul(params, -1, adapted_params)
        meta_loss = jnp.mean(outer_losses)

        return (meta_loss, outer_metrics), meta_grad

    def update(
        self,
        state: _ReptileState,
        train_batch: Any,
        validation_batch: Any,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = self.outer_loss_value_and_grad(
            state.params,
            state.static,
            self.init_hparams,
            train_batch,
            validation_batch,
            self.cfg.inner_steps,
        )

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = _ReptileState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
