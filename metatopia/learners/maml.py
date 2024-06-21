from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

import metatopia as mtp

from .base_learner import (
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)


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
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    context_filter: PyTree[AxisSpec]
    shared_filter: PyTree[AxisSpec]

    def __init__(
        self,
        model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        context_filter: PyTree[AxisSpec] = eqx.is_array,
        shared_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.model = model

        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

        self.context_filter = context_filter
        self.shared_filter = shared_filter

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return _MAMLState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def meta_loss_value_and_grad(
        self, params, static, train_batch, test_batch, steps
    ):
        def multi_task_loss(params, static, train_batch, test_batch, steps):
            # In MAML, we adapt the model parameters on the train_batch and
            # evaluate the model on the test_batch.
            (adapted_params, static), losses, metrics = (
                self.adapt_and_evaluate(
                    params,
                    static,
                    adapt_batch=train_batch,
                    evaluate_batch=test_batch,
                    steps=steps,
                )
            )

            return jnp.mean(losses), metrics

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            multi_task_loss, has_aux=True
        )(params, static, train_batch, test_batch, steps)

        return (meta_loss, metrics), meta_grad

    def update(
        self,
        state: _MAMLState,
        train_batch: Any,
        test_batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        (meta_loss, metrics), meta_grad = self.meta_loss_value_and_grad(
            state.params,
            state.static,
            train_batch,
            test_batch,
            cfg.inner_steps,
        )

        # jax.debug.print("meta_grad {x}", x=tree_l2_norm(meta_grad))

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = _MAMLState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
