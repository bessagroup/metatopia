from typing import Any, Callable, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optax
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import append_final_results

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

    def update(self, state: ReptileState, batch: Any, cfg: mtp.LearnerConfig):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        def meta_loss_and_grad(params, static, batch, steps):
            adapted_params, losses, metrics = self.adapt_and_evaluate(
                params, static, batch, steps
            )

            meta_grad = jtu.tree_map(jnp.subtract, params, adapted_params)
            meta_grad = jtu.tree_map(jnp.mean, meta_grad)

            meta_loss = jnp.mean(losses)

            return (meta_loss, metrics), meta_grad

        (meta_loss, metrics), meta_grad = meta_loss_and_grad(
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


# class Reptile(AbstractMetaLearner):
#     """
#     https://arxiv.org/pdf/1803.02999.pdf
#     """

#     def initialise_learner_state(self, *, key):
#         params, static = eqx.partition(self.model, eqx.is_array)

#         return ReptileState(params=params,
#                             static=static,
#                             opt_state=self.meta_opt.init(params),
#                             n_steps=jnp.array(0))

#     def meta_grad(self, adapted_params, meta_params, inner_lr, inner_steps):
#         avg_adapted_params = tree_mean(adapted_params, axis=0)
#         meta_grad = tree_add_scalar_mul(meta_params, -1.0, avg_adapted_params)
#         return jtu.tree_map(lambda x: x / (inner_lr * inner_steps), meta_grad)

#     def get_update_fn(self, static_state, learner_cfg, task_generator_fn):
#         def update_fn(carry, _):
#             dynamic_state, key = carry
#             meta_state = eqx.combine(static_state, dynamic_state)

#             key, subkey = jr.split(key, 2)

#             train_batch, _ = task_generator_fn(
#                 batch_size=learner_cfg.batch_size, key=subkey)

#             adapted_params, inner_losses, metrics = self.adapt(
#                 meta_state.params, meta_state.static, train_batch,
#                 learner_cfg.inner_steps)

#             meta_losses = self.evaluate(adapted_params, meta_state.static,
#                                         train_batch)
#             meta_loss = tree_mean(meta_losses, axis=0)

#             meta_grad = self.meta_grad(adapted_params, meta_state.params,
#                                        learner_cfg.inner_lr,
#                                        learner_cfg.inner_steps)

#             updates, opt_state = self.meta_opt.update(meta_grad,
#                                                       meta_state.opt_state)

#             params = eqx.apply_updates(meta_state.params, updates)

#             # Evaluates to True if log_every_n is not 0 or None
#             if self.log_every_n:
#                 verbose_print(meta_state.n_steps, meta_loss,
#                               learner_cfg.outer_steps, self.log_every_n)

#             new_state = ReptileState(params=params,
#                                      static=meta_state.static,
#                                      opt_state=opt_state,
#                                      n_steps=meta_state.n_steps + 1)

#             new_dynamic_state, new_static_state = eqx.partition(
#                 new_state, eqx.is_array)

#             assert eqx.tree_equal(static_state, new_static_state) is True

#             return (new_dynamic_state, key), (meta_loss, metrics)

#         return update_fn
