from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax
from jax.scipy.sparse.linalg import cg
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import tree_mean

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

        return _iMAMLState(
            params=params, static=static, opt_state=self.meta_opt.init(params)
        )

    def meta_loss_value_and_grad_single(
        self, params, static, train_sample, test_sample, steps
    ):

        # Step 1: Obtain task parameters by adapting on the train batch.
        # Algorithm 2, Line 3.
        adapted_params, static, inner_losses, metrics = self.adapt_single_task(
            params,
            static,
            train_sample,
            steps,
        )

        def outer_loss_closure(params):
            loss, metrics = self.outer_loss_fn(params, static, test_sample)
            return loss, metrics

        # partial_outer_grads is the gradient of the outer loss w.r.t.
        # the adapted parameters, see Algorithm 2, Line 4.
        (meta_loss, metrics), partial_outer_grads = eqx.filter_value_and_grad(
            outer_loss_closure, has_aux=True
        )(adapted_params)

        def inner_loss_closure(params):
            inner_loss, _ = self.inner_loss_fn(params, static, train_sample)
            return inner_loss

        # Now we need the other term with implicit differentiation.
        # Compute the indirect gradient w.r.t. hyperparameters
        inner_grad_fn = eqx.filter_grad(inner_loss_closure)

        # Compute the Hessian-vector product
        cg_reg = 0.0
        cg_damping = 1.0
        steps_cg = 10

        _, hvp_fn = jax.linearize(inner_grad_fn, adapted_params)

        def hvp_fn_dampened(tangents):
            def damping_fn(h, t):
                return cg_reg * t + h / cg_damping

            return jt.map(damping_fn, hvp_fn(tangents), tangents)

        inv_hvp, _ = cg(
            A=hvp_fn_dampened, b=partial_outer_grads, maxiter=steps_cg
        )

        # jax.debug.print("inv_hvp {x}", x=inv_hvp)

        # [NOTE] Everything works until here!
        _, partial_outer_grads_indirect = jax.jvp(
            fun=inner_grad_fn,
            primals=[adapted_params],
            tangents=[inv_hvp],
        )

        meta_grad = partial_outer_grads

        # jax.debug.print("params {x}", x=params

        meta_grad = jt.map(
            jnp.subtract,
            partial_outer_grads,
            partial_outer_grads_indirect,
        )

        # inv_hvp = self.inverse_hvp(inner_grad_fn, grads_outer_param, params_adapted)
        # _, grads_outer_hparam_indirect = jax.jvp(
        #     fun=lambda p: jax.grad(lambda hp: loss_fn_inner(rng_jvp, p, hp))(hparams),
        #     primals=[params_adapted],
        #     tangents=[inv_hvp]
        # )

        # def multi_task_loss(params, static, train_batch, test_batch, steps):
        #     # In iMAML, we adapt the model parameters on the train_batch and
        #     # evaluate the model on the test_batch.
        #     (adapted_params, static), losses, metrics = (
        #         self.adapt_and_evaluate(
        #             params,
        #             static,
        #             adapt_batch=train_batch,
        #             evaluate_batch=test_batch,
        #             steps=steps,
        #         )
        #     )

        #     return jnp.mean(losses), metrics

        # (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
        #     multi_task_loss, has_aux=True
        # )(params, static, train_batch, test_batch, steps)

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

        meta_loss = tree_mean(meta_losses)
        meta_grad = tree_mean(meta_grads)

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = _iMAMLState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
