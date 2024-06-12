import equinox as eqx
import jax.random as jr
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import PyTree
from typing import Any, Callable, Tuple
import jax
import optax
from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
    SimpleMetaModel,
    AbstractMetaModel,
)
from metatopia.utils import verbose_print, tree_l2_norm, tree_mean
from equinox import AbstractVar
from metatopia.utils import append_final_results
import equinox.internal as eqxi
import metatopia as mtp
from functools import partial


class MAMLState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: optax.OptState


class MAML(AbstractMetaLearner):
    meta_model: SimpleMetaModel
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable

    def __init__(
        self,
        meta_model: SimpleMetaModel,
        inner_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
    ):

        self.meta_model = meta_model
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = self.meta_model.partition()

        return MAMLState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    # def adapt_single_task(
    #     self, params: PyTree, static: PyTree, sample: Any, steps: int
    # ) -> Tuple[PyTree, jnp.ndarray, PyTree]:
    #     """
    #     This function adapts the meta_model parameters based on a single task
    #     using the inner optimizer. It iteratively applies gradient
    #     updates to the meta_model parameters for a number of steps defined by
    #     inner_steps.
    #     """
    #     # Initialise the inner optimiser and preprocess the sample
    #     opt_state = self.inner_opt.init(params)

    #     def scan_fn(carry, _):
    #         params, opt_state = carry

    #         (loss, metrics), grads = jax.value_and_grad(
    #             self.inner_loss_fn, has_aux=True
    #         )(params, static, sample)

    #         updates, opt_state = self.inner_opt.update(grads, opt_state)
    #         params = eqx.apply_updates(params, updates)

    #         # Loss and aux are accumulated
    #         return (params, opt_state), (loss, metrics)

    #     (adapted_params, _), (inner_losses, metrics) = eqxi.scan(
    #         scan_fn,
    #         (params, opt_state),
    #         None,
    #         length=steps,
    #         kind="checkpointed",
    #     )

    #     final_loss, final_metrics = self.inner_loss_fn(
    #         adapted_params, static, sample
    #     )

    #     inner_losses = append_final_results(inner_losses, final_loss)
    #     metrics = append_final_results(metrics, final_metrics)

    #     return adapted_params, inner_losses, metrics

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

            (adapted_params, _), (inner_losses, metrics) = eqxi.scan(
                scan_fn,
                (params, opt_state),
                None,
                length=steps,
                kind="checkpointed",
            )

            return adapted_params, inner_losses, metrics

        return eqx.filter_vmap(single_task, in_axes=(None, None, 0, None))(
            params, static, batch, steps
        )

    def update(self, state: MAMLState, batch: Any, cfg: mtp.LearnerConfig):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        def multi_task_loss(params, static, batch_train, batch_test, steps):

            _, losses, metrics = self.adapt_and_evaluate(
                params, static, batch_train, batch_test, steps
            )
            return jnp.mean(losses), metrics

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            multi_task_loss, has_aux=True
        )(
            state.params,
            state.static,
            batch["train"],
            batch["test"],
            cfg.inner_steps,
        )
        meta_grad = tree_mean(meta_grad, axis=0)

        # Calculate the update
        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)

        # Apply the update
        params = eqx.apply_updates(state.params, updates)

        new_state = MAMLState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics

        # meta_loss, meta_grad, metrics = self.multi_task_loss_and_grad(
        #     state.params, state.static, batch, cfg.inner_steps
        # )

        # # Calculate the update
        # updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)

        # # Apply the update
        # params = eqx.apply_updates(state.params, updates)

        # new_state = MAMLState(
        #     params=params, static=state.static, opt_state=opt_state
        # )

        # return new_state, meta_loss, metrics

    # def single_task_loss_and_grad(self, params, static, sample, steps):
    #     """
    #     Adapt the meta-learner to a single task and evaluate the loss and gradient
    #     on a test sample. This is used in MAML-like algorithms.
    #     """

    #     def task_rollout_and_eval(params):
    #         adapted_params, _, logs = self.adapt_single_task(
    #             params, static, sample["train"], steps
    #         )

    #         meta_loss, metrics = self.evaluate_single_task(
    #             adapted_params, static, sample["test"]
    #         )

    #         return meta_loss, metrics

    #     (meta_loss, metrics), meta_grad = jax.value_and_grad(
    #         task_rollout_and_eval, has_aux=True
    #     )(params)

    #     return meta_loss, meta_grad, metrics

    # def multi_task_loss_and_grad(self, params, static, batch, steps):
    #     """
    #     Evaluates the meta-learner loss and gradient on a batch of tasks.
    #     """
    #     meta_losses, meta_grads, metrics = eqx.filter_vmap(
    #         self.single_task_loss_and_grad, in_axes=(None, None, 0, None)
    #     )(params, static, batch, steps)

    #     meta_loss = jnp.mean(meta_losses, axis=0)
    #     meta_grad = tree_mean(meta_grads, axis=0)

    #     return meta_loss, meta_grad, metrics
