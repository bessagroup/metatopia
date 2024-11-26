import equinox as eqx  # noqa: I001
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax

from typing import Any, Callable

from metatopia.utils import tree_extend, tree_l2_norm

from metatopia._custom_types import (
    AxisSpec,
    MetaLosses,
    MetaMetrics,
    TaskLosses,
    TaskMetrics,
)
from jaxtyping import PyTree

from typing import Callable
from metatopia.learners import AbstractMetaLearner


class Leap(AbstractMetaLearner):
    name: str = "Leap"
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]

    norm: bool
    manifold_loss: bool
    stabilize: bool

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
        norm: bool = True,  # whether to use path length or energy
        manifold_loss: bool = False,  # whether to include loss in the manifold distance
        stabilize: bool = True,
    ):

        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter
        self.norm = norm
        self.manifold_loss = manifold_loss
        self.stabilize = stabilize

    def compute_manifold_norm(self, params_new, params, loss_delta):
        tree_diff = jt.map(jnp.subtract, params_new, params)

        squared_diff = tree_l2_norm(tree_diff, squared=True, mean=False)

        if self.manifold_loss:
            squared_diff += loss_delta**2

        if self.norm:
            return jnp.sqrt(squared_diff)
        else:
            return squared_diff

    def compute_meta_gradient_increment(
        self, params_new, params, loss_new, loss, grad
    ):
        loss_delta = loss_new - loss

        if self.stabilize:
            loss_delta = -jnp.abs(loss_delta)

        if self.norm:
            norm = self.compute_manifold_norm(params_new, params, loss_delta)
        else:
            norm = 1.0

        meta_grad_increment = jt.map(
            jnp.subtract, params, params_new
        )  # Similar to Reptile

        if self.manifold_loss:
            meta_grad_increment = jt.map(
                lambda x, y: x - loss_delta * y,
                meta_grad_increment,
                grad,
            )

        meta_grad_increment = jt.map(lambda x: x / norm, meta_grad_increment)
        return meta_grad_increment

    def inner_step(self, params, static, opt_state, batch, meta_grad_accum):
        (loss, metrics), grad = eqx.filter_value_and_grad(
            self.task_loss_fn, has_aux=True
        )(params, static, batch)

        # Parameter update
        updates, opt_state = self.task_opt.update(grad, opt_state)
        params_new = eqx.apply_updates(params, updates)

        # This cannot be avoided
        loss_new, _ = self.task_loss_fn(params_new, static, batch)

        meta_grad_increment = self.compute_meta_gradient_increment(
            params_new, params, loss_new, loss, grad
        )

        meta_grad_accum = jt.map(jnp.add, meta_grad_accum, meta_grad_increment)

        return params_new, opt_state, meta_grad_accum, loss, metrics

    def multi_task_rollout(
        self,
        task_params: PyTree,
        task_static: PyTree,
        batch: Any,
        task_steps: int,
    ):
        """
        Uses the inner-step specific to Leap. Can be understood as a
        multi-task rollout.
        """

        def _single_task_rollout(
            task_params: PyTree,
            task_static: PyTree,
            sample: Any,
            task_steps: int,
        ):
            """
            Compute meta-loss and accumulated meta-gradient.
            """

            def scan_fn(carry, _):
                task_params, opt_state, meta_grad_accum = carry
                task_params_new, opt_state, meta_grad_accum, loss, metrics = (
                    self.inner_step(
                        task_params,
                        task_static,
                        opt_state,
                        sample,
                        meta_grad_accum,
                    )
                )

                return (task_params_new, opt_state, meta_grad_accum), (
                    loss,
                    metrics,
                )

            meta_grad_accum = jt.map(jnp.zeros_like, task_params)
            opt_state = self.task_opt.init(task_params)

            init_carry = (task_params, opt_state, meta_grad_accum)

            (task_params, opt_state, meta_grad_accum), (losses, metrics) = (
                eqxi.scan(
                    scan_fn,
                    init_carry,
                    None,
                    length=task_steps,
                    kind="checkpoint",
                )
            )

            # Calculate final loss and metrics explicitly
            final_loss, final_metrics = self.task_loss_fn(
                task_params, task_static, sample
            )

            losses = tree_extend(losses, final_loss)
            metrics = tree_extend(metrics, final_metrics)

            return task_params, task_static, meta_grad_accum, losses, metrics

        # Batched adaptation
        adapted_params, _, meta_grad_accum, losses, metrics = eqx.filter_vmap(
            _single_task_rollout, in_axes=(None, None, 0, None)
        )(task_params, task_static, batch, task_steps)

        # Calculate the validation loss
        return adapted_params, meta_grad_accum, losses, metrics

    def update(
        self,
        meta_params: PyTree,
        meta_static: PyTree,
        meta_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any,
        task_steps: int,
    ):

        model = eqx.combine(meta_params, meta_static)
        task_params, task_static = eqx.partition(model, self.task_filter)

        adapted_params, meta_grads, losses, metrics = self.multi_task_rollout(
            task_params, task_static, train_batch, task_steps
        )

        meta_losses, meta_metrics = eqx.filter_vmap(
            self.meta_loss_fn, in_axes=(0, None, 0)
        )(adapted_params, task_static, validation_batch)

        meta_loss = jnp.mean(meta_losses)

        # Average the meta-gradient across batches
        meta_grad = jt.map(lambda g: g.mean(axis=0), meta_grads)

        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)

        return (
            meta_params,
            meta_static,
            meta_opt_state,
            meta_loss,
            meta_metrics,
        )
