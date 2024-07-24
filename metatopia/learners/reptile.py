from typing import Any, Callable, Tuple, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optax
import optimistix as optix
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import (
    append_final_results,
    tree_add_scalar_mul,
    tree_l2_norm,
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

        if self.context_filter is not None:
            mtp.logger.warning(
                "Note that Reptile meta-update rule is not "
                "compatible with ANIL or CAVIA context filters."
            )

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return _ReptileState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        def _adapt(params: PyTree, static: PyTree, sample: Any, steps: int):
            """
            Single task adaptation.
            """

            atol = 1e-4
            rtol = 1e-4

            norm = optix.max_norm

            def scan_fn(carry, _):
                params, opt_state, loss_old, step = carry

                (loss, metrics), grads = jax.value_and_grad(
                    self.inner_loss_fn, has_aux=True
                )(params, static, sample)

                loss_scale = atol + rtol * jnp.abs(loss_old)
                loss_diff = loss - loss_old

                change = norm(jnp.abs(loss_diff) / loss_scale)
                loss_converged = change < 1.0

                # FOR STANDARD PLOTTING
                loss_converged = False

                step = jax.lax.cond(
                    loss_converged, lambda s: s, lambda s: s + 1, step
                )

                def update_params(args):
                    params, grads, opt_state = args
                    updates, opt_state = self.inner_opt.update(
                        grads, opt_state
                    )
                    params = eqx.apply_updates(params, updates)
                    return params, opt_state

                def no_op(args):
                    params, grads, opt_state = args
                    return params, opt_state

                params, opt_state = jax.lax.cond(
                    loss_converged,
                    no_op,
                    update_params,
                    (params, grads, opt_state),
                )

                return (params, opt_state, loss, step), (loss, metrics)

            opt_state = self.inner_opt.init(params)

            # [NOTE:] Here it does not make sense to checkpoint
            (adapted_params, _, _, step), (inner_losses, metrics) = eqxi.scan(
                scan_fn,
                (params, opt_state, jnp.finfo(jnp.float64).max, jnp.array(0)),
                jnp.arange(steps),
                kind="lax",
            )

            # jax.debug.print("Converged in {x} steps.", x=step)

            final_loss, final_metrics = self.inner_loss_fn(
                adapted_params, static, sample
            )

            # Calculate the final loss and metrics.
            inner_losses = append_final_results(inner_losses, final_loss)
            metrics = append_final_results(metrics, final_metrics)

            return adapted_params, inner_losses, metrics

        adapted_params, inner_losses, metrics = eqx.filter_vmap(
            _adapt, in_axes=(None, None, 0, None)
        )(params, static, batch, steps)

        return (adapted_params, static), inner_losses, metrics

    def outer_loss_value_and_grad(
        self, params, static, train_batch, validation_batch, steps
    ):
        (
            (adapted_params, adapted_static),
            (_, outer_losses),
            (_, outer_metrics),
        ) = self.adapt_and_evaluate(
            params,
            static,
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
