from typing import Any, Callable, Tuple, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

from metatopia.utils import append_final_results

from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)

from metatopia.utils import tree_l2_norm


AxisSpec = Union[bool, Callable[[Any], bool]]


class _MAMLState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: optax.OptState


class MAML(AbstractMetaLearner):
    """
    https://arxiv.org/abs/1703.03400

    """

    name: str = "MAML"
    model: eqx.Module
    cfg: Any
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    context_filter: PyTree[AxisSpec]
    shared_filter: PyTree[AxisSpec]
    use_grad_checkpointing: bool
    multi_step: bool
    first_order: bool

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
    ):
        self.model = model
        self.cfg = cfg

        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

        self.context_filter = context_filter
        self.shared_filter = shared_filter

        # if there is no corresponding key in the config, set it to False
        self.use_grad_checkpointing = cfg.get("use_grad_checkpointing", False)
        self.multi_step = cfg.get("multi_step", False)
        self.first_order = cfg.get("first_order", False)

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return _MAMLState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:
        """
        Inputs to this function should represent the shared parameters/static
        of the model.
        """

        def _adapt(params: PyTree, static: PyTree, sample: Any, steps: int):
            """
            Single task adaptation.
            """

            def scan_fn(carry, _):
                params, opt_state = carry
                (loss, metrics), grads = jax.value_and_grad(
                    self.inner_loss_fn, has_aux=True
                )(params, static, sample)
                
                if self.first_order:
                    grads = jax.lax.stop_gradient(grads)

                updates, opt_state = self.inner_opt.update(grads, opt_state)
                params = eqx.apply_updates(params, updates)

                return (params, opt_state), (loss, metrics)

            opt_state = self.inner_opt.init(params)

            (adapted_params, _), (inner_losses, metrics) = eqxi.scan(
                scan_fn,
                (params, opt_state),
                jnp.arange(steps),
                kind=("checkpoint" if self.use_grad_checkpointing else "lax"),
            )

            final_loss, final_metrics = self.inner_loss_fn(
                adapted_params, static, sample
            )

            # Calculate the final loss and metrics.
            inner_losses = append_final_results(inner_losses, final_loss)
            metrics = append_final_results(metrics, final_metrics)

            return adapted_params, inner_losses, metrics

        # Adapt context only
        adapted_params, inner_losses, metrics = eqx.filter_vmap(
            _adapt, in_axes=(None, None, 0, None)
        )(params, static, batch, steps)

        return (adapted_params, static), inner_losses, metrics

    def outer_loss(self, params, static, train_batch, validation_batch, steps):
        _, (inner_losses, outer_losses), (inner_metrics, outer_metrics) = (
            self.adapt_and_evaluate(
                params,
                static,
                train_batch,
                validation_batch,
                steps,
            )
        )

        # Alternatively, we could use a multi-step loss from MAML++,
        # which is a weighted sum of the losses over the adaptation.

        if self.multi_step:
            # For now, no discounting but it seems like a reasonable
            # thing to do.
            discount_factor = 1.0
            discounts = jnp.power(discount_factor, jnp.arange(steps + 1)[::-1])

            # Compute the weighted sum of losses using discount factors.
            sum_inner_losses = eqx.filter_vmap(
                lambda l: jnp.dot(l, discounts)
            )(inner_losses)
            meta_loss = jnp.mean(sum_inner_losses, axis=0)

        else:
            meta_loss = jnp.mean(outer_losses, axis=0)

        return meta_loss, outer_metrics

    def update(
        self,
        state: _MAMLState,
        train_batch: Any,
        validation_batch: Any,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = jax.value_and_grad(
            self.outer_loss, has_aux=True
        )(
            state.params,
            state.static,
            train_batch,
            validation_batch,
            self.cfg.inner_steps,
        )
        # meta_grad_norm = tree_l2_norm(meta_grad, mean=True)

        # jax.debug.print("meta gradient norm {x}",x=meta_grad_norm)

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = _MAMLState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
