from typing import Any, Callable, Tuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import PyTree

import metatopia as mtp

from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)


class CAVIAState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: PyTree


# [NOTE] - We should make an abstract class called ContextAbstractMetaLearner
# which is what we essentially have as CAVIA now
class CAVIA(eqx.Module):
    name: str = "CAVIA"
    base_learner: AbstractMetaLearner
    model: eqx.Module

    shared_filter: Callable
    context_filter: Callable

    @property
    def inner_loss_fn(self):
        return self.base_learner.inner_loss_fn

    @property
    def outer_loss_fn(self):
        return self.base_learner.outer_loss_fn

    @property
    def meta_opt(self):
        return self.base_learner.meta_opt

    @property
    def inner_opt(self):
        return self.base_learner.inner_opt

    @property
    def adapt_and_evaluate(self):
        return self.base_learner.adapt_and_evaluate

    def __init__(
        self,
        base_learner: AbstractMetaLearner,
        model: eqx.Module,
        context_filter: Callable,
        shared_filter: Callable,
    ):
        self.base_learner = base_learner
        self.model = model

        self.context_filter = context_filter
        self.shared_filter = shared_filter

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return CAVIAState(
            params=params,
            static=static,
            opt_state=self.meta_opt.init(params),
        )

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        return self.base_learner.adapt(params, static, batch, steps)

    def update(self, state: CAVIAState, batch: Any, cfg: mtp.LearnerConfig):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        # Params should be the first argument cause it's the one that will be updated
        def multi_task_loss(params, static, batch, steps):
            # Extract the context parameters
            meta_model = eqx.combine(params, static)
            context_params, context_static = eqx.partition(
                meta_model, self.context_filter
            )

            # Adapt only the context parameters
            _, losses, metrics = self.base_learner.adapt_and_evaluate(
                context_params, context_static, batch, steps
            )

            return jnp.mean(losses), metrics

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            multi_task_loss, has_aux=True
        )(
            state.params,
            state.static,
            batch,
            cfg.inner_steps,
        )

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = CAVIAState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics


# class CAVIA(AbstractMetaLearner):

#     def single_task_loss_and_grad(self, params, static, context_params,
#                                   context_static, sample, inner_steps):
#         """
#         Adapt the meta-learner to a single task and evaluate the loss and gradient
#         on a test sample. This is used in MAML-like algorithms.
#         """
#         # Unpack the samples
#         test_sample, train_sample = sample
#         test_sample = self.preprocess_sample_fn(test_sample)
#         train_sample = self.preprocess_sample_fn(train_sample)

#         context_filter, shared_filter = self.get_tree_filters()

#         def task_rollout_and_eval(params):
#             # Combine the params and static
#             model = eqx.combine(params, static)
#             context_params, context_static = eqx.partition(
#                 model, filter_spec=context_filter)

#             adapted_params, _, logs = self.adapt_single_task(
#                 context_params, context_static, train_sample, inner_steps)

#             meta_loss = self.evaluate_single_task(adapted_params,
#                                                   context_static, test_sample)

#             return meta_loss, logs

#         (meta_loss,
#          logs), meta_grad = jax.value_and_grad(task_rollout_and_eval,
#                                                has_aux=True)(params)

#         return meta_loss, meta_grad, logs

#     def multi_task_loss_and_grad(self, params, static, context_params,
#                                  context_static, batch, inner_steps):
#         """
#         Evaluates the meta-learner loss and gradient on a batch of tasks.
#         """
#         meta_losses, meta_grads, metrics = eqx.filter_vmap(
#             self.single_task_loss_and_grad,
#             in_axes=(None, None, None, None, 0,
#                      None))(params, static, context_params, context_static,
#                             batch, inner_steps)

#         meta_loss = tree_mean(meta_losses, axis=0)
#         meta_grad = tree_mean(meta_grads, axis=0)

#         return meta_loss, meta_grad, metrics

#     def get_tree_filters(self):
#         # Context filters
#         context_filter = jax.tree_util.tree_map(lambda _: False, self.model)
#         context_filter = eqx.tree_at(
#             lambda tree: tree.context_params,
#             context_filter,
#             replace=True,
#         )

#         # Shared param filters
#         shared_filter = jax.tree_util.tree_map(eqx.is_array, self.model)
#         shared_filter = eqx.tree_at(
#             lambda tree: tree.context_params,
#             shared_filter,
#             replace=False,
#         )

#         return context_filter, shared_filter

#     def initialise_learner_state(self, *, key):
#         context_filter, shared_filter = self.get_tree_filters()
#         context_params, context_static = eqx.partition(
#             self.model, filter_spec=context_filter)

#         params, static = eqx.partition(self.model, filter_spec=shared_filter)

#         return CAVIAState(context_params=context_params,
#                           context_static=context_static,
#                           params=params,
#                           static=static,
#                           opt_state=self.meta_opt.init(params),
#                           n_steps=jnp.array(0))

#     def get_update_fn(self, static_state, learner_cfg, task_generator_fn):

#         def update_fn(carry, _):
#             dynamic_state, key = carry
#             meta_state = eqx.combine(static_state, dynamic_state)
#             key, subkey = jr.split(key, 2)

#             batch = task_generator_fn(batch_size=learner_cfg.batch_size,
#                                       key=subkey)

#             meta_loss, meta_grad, metrics = self.multi_task_loss_and_grad(
#                 meta_state.params, meta_state.static,
#                 meta_state.context_params, meta_state.context_static, batch,
#                 learner_cfg.inner_steps)

#             updates, meta_opt_state = self.meta_opt.update(
#                 meta_grad, meta_state.opt_state)

#             meta_params = eqx.apply_updates(meta_state.params, updates)
#             # meta_opt_state = meta_state.opt_state

#             if self.log_every_n:
#                 verbose_print(meta_state.n_steps, meta_loss,
#                               learner_cfg.outer_steps, self.log_every_n)

#             new_state = CAVIAState(params=meta_params,
#                                    static=meta_state.static,
#                                    context_params=meta_state.context_params,
#                                    context_static=meta_state.context_static,
#                                    opt_state=meta_opt_state,
#                                    n_steps=meta_state.n_steps + 1)

#             new_dynamic_state, new_static_state = eqx.partition(
#                 new_state, eqx.is_array)

#             assert eqx.tree_equal(static_state, new_static_state) is True

#             # Return the updated meta-parameters and key, and corresponding losses
#             return (new_dynamic_state, key), (meta_loss, metrics)

#         return update_fn
