from typing import Any, Callable, Tuple, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax
from jax.scipy.sparse.linalg import cg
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


class _iMAMLState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: optax.OptState


class iMAML(AbstractMetaLearner):
    """
    Implicit MAML:
    https://arxiv.org/abs/1909.04630

    """

    name: str = "iMAML"
    model: eqx.Module
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    context_filter: PyTree[AxisSpec]
    shared_filter: PyTree[AxisSpec]
    cg_reg: float
    cg_damping: float
    lambda_: float

    def __init__(
        self,
        model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        cg_reg: float = 1.0,
        cg_damping: float = 10.0,
        lambda_: float = 0.5,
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

        self.cg_damping = cg_damping
        self.cg_reg = cg_reg
        self.lambda_ = lambda_

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return _iMAMLState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def proximal_regularization(self, params, init_params):
        diff = tree_add_scalar_mul(params, -1.0, init_params)
        reg = self.lambda_ * 0.5 * tree_l2_norm(diff, squared=True)
        return reg

    def imaml_inner_loss(self, params, static, sample, init_params):
        loss, metrics = self.inner_loss_fn(params, static, sample)
        reg = self.proximal_regularization(params, init_params)
        return loss + reg, metrics

    def adapt_single_task(
        self, params: PyTree, static: PyTree, sample: Any, steps: int
    ):
        init_params = params

        def scan_fn(carry, _):
            params, opt_state = carry
            (loss, metrics), grads = jax.value_and_grad(
                self.imaml_inner_loss, has_aux=True
            )(params, static, sample, init_params)

            updates, opt_state = self.inner_opt.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            return (params, opt_state), (loss, metrics)

        opt_state = self.inner_opt.init(params)

        (adapted_params, _), (inner_losses, metrics) = jax.lax.scan(
            scan_fn, (params, opt_state), jnp.arange(steps)
        )

        # final_loss, final_metrics = self.implix(
        #     adapted_params, static, sample
        # )
        # inner_losses = append_final_results(inner_losses, final_loss)
        # metrics = append_final_results(metrics, final_metrics)

        return adapted_params, static, inner_losses, metrics

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        model = eqx.combine(params, static)
        context_params, context_static = eqx.partition(
            model, self.context_filter
        )

        adapted_params, static, inner_losses, metrics = eqx.filter_vmap(
            self.adapt_single_task, in_axes=(None, None, 0, None)
        )(context_params, context_static, batch, steps)

        # [NOTE]: Returning the context_static ensures that the model
        # can be correctly reconstructed for evaluation.

        return (adapted_params, context_static), inner_losses, metrics

    def adapt_and_evaluate(
        self,
        params: PyTree,
        static: PyTree,
        adapt_batch: Any,
        evaluate_batch: Any,
        steps: int,
    ) -> Tuple[Tuple[PyTree, PyTree], jax.Array, PyTree]:

        (adapted_params, static), inner_losses, metrics = self.adapt(
            params, static, adapt_batch, steps
        )

        losses, metrics = eqx.filter_vmap(
            self.outer_loss_fn, in_axes=(0, None, 0)
        )(adapted_params, static, evaluate_batch)

        return (adapted_params, static), losses, metrics

    def hessian_vector_product(self, params, static, train_sample):
        train_loss = lambda primals: self.inner_loss_fn(
            primals, static, train_sample
        )[0]
        _, hvp_fn = jax.linearize(jax.grad(train_loss), params)

        def _hvp_dampened(tangents):
            damping = lambda h, t: (1.0 + self.cg_reg) * t + h / (
                self.lambda_ + self.cg_damping
            )
            return jt.map(damping, hvp_fn(tangents), tangents)

        return _hvp_dampened

    def meta_loss_value_and_grad_single(
        self, params, static, train_sample, test_sample, steps
    ):
        # Adapt on the training batch
        adapted_params, static, inner_losses, metrics = self.adapt_single_task(
            params,
            static,
            train_sample,
            steps,
        )

        test_loss = lambda params: self.outer_loss_fn(
            params, static, test_sample
        )[0]

        meta_loss, partial_grad = jax.value_and_grad(test_loss)(adapted_params)

        hvp_fn = self.hessian_vector_product(
            adapted_params, static, train_sample
        )

        cg_steps = 10

        meta_grad, _ = cg(
            A=hvp_fn,
            b=partial_grad,
            maxiter=cg_steps,
        )

        return (meta_loss, metrics), meta_grad

    def update(
        self,
        state: _iMAMLState,
        train_batch: Any,
        test_batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        # (meta_losses, metrics), meta_grads = self.meta_loss_value_and_grad(
        #     state.params,
        #     state.static,
        #     train_batch,
        #     test_batch,
        #     cfg.inner_steps,
        # )

        (meta_losses, metrics), meta_grads = eqx.filter_vmap(
            self.meta_loss_value_and_grad_single,
            in_axes=(None, None, 0, 0, None),
        )(
            state.params,
            state.static,
            train_batch,
            test_batch,
            cfg.inner_steps,
        )

        # Compute the mean of the meta-losses and meta-grads
        meta_loss = tree_mean(meta_losses)
        meta_grad = tree_mean(meta_grads)
        # jax.debug.print("Meta grad norm {x}", x=tree_l2_norm(meta_grad))

        # jax.debug.print("meta_loss: {x}", x=meta_loss)

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = _iMAMLState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
