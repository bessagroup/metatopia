from typing import Any, Callable, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optax
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import (
    append_final_results,
    tree_add_scalar_mul,
    tree_mean,
)

from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)


class ReptileState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: optax.OptState


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    name: str = "Reptile"
    model: eqx.Module
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable

    def __init__(
        self,
        model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
    ):
        self.model = model

        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, eqx.is_array)

        return ReptileState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        def single_task(params, static, sample, steps):
            def scan_fn(carry, _):
                params, opt_state = carry

                (loss, metrics), grads = jax.value_and_grad(
                    self.inner_loss_fn, has_aux=True
                )(params, static, sample)

                updates, opt_state = self.inner_opt.update(grads, opt_state)

                params = eqx.apply_updates(params, updates)

                return (params, opt_state), (loss, metrics)

            opt_state = self.inner_opt.init(params)

            (adapted_params, _), (inner_losses, metrics) = jax.lax.scan(
                scan_fn, (params, opt_state), None, length=steps
            )

            final_loss, final_metrics = self.inner_loss_fn(
                adapted_params, static, sample
            )
            inner_losses = append_final_results(inner_losses, final_loss)
            metrics = append_final_results(metrics, final_metrics)

            return adapted_params, inner_losses, metrics

        return eqx.filter_vmap(single_task, in_axes=(None, None, 0, None))(
            params, static, batch, steps
        )

    def meta_loss_and_grad(self, params, static, batch, steps):
        adapted_params, losses, metrics = self.adapt_and_evaluate(
            params, static, batch, steps
        )

        # Average the adapted parameters across batch
        adapted_params = tree_mean(adapted_params)
        meta_grad = tree_add_scalar_mul(params, -1, adapted_params)
        meta_loss = jnp.mean(losses)

        return (meta_loss, metrics), meta_grad

    def update(self, state: ReptileState, batch: Any, cfg: mtp.LearnerConfig):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        (meta_loss, metrics), meta_grad = self.meta_loss_and_grad(
            state.params,
            state.static,
            batch,
            cfg.inner_steps,
        )

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = ReptileState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
