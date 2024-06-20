"""
Module description
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax
from equinox import AbstractVar
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import append_final_results


AxisSpec = Union[bool, Callable[[Any], bool]]


# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "WIP"


# =============================================================================
class AbstractMetaLearnerState(eqx.Module, strict=True):
    """
    Base class for the state of a meta-learner.
    """

    params: AbstractVar[PyTree]
    static: AbstractVar[PyTree]
    opt_state: AbstractVar[optax.OptState]


class AbstractMetaLearner(eqx.Module, strict=True):
    model: AbstractVar[eqx.Module]

    inner_opt: AbstractVar[optax.GradientTransformation]
    meta_opt: AbstractVar[optax.GradientTransformation]

    inner_loss_fn: AbstractVar[Callable]
    outer_loss_fn: AbstractVar[Callable]

    context_filter: AbstractVar[PyTree[AxisSpec]]
    shared_filter: AbstractVar[PyTree[AxisSpec]]

    name: AbstractVar[str]

    @abstractmethod
    def init_state(self) -> AbstractMetaLearnerState:
        """
        Returns the initial state for the meta-learner.
        """

    @abstractmethod
    def meta_loss_value_and_grad(
        self, params, static, train_batch, test_batch, steps
    ):
        """
        Returns the meta loss value and its gradient.
        """

    @abstractmethod
    def update(
        self,
        state: AbstractMetaLearnerState,
        train_batch: Any,
        test_batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        pass

    # [NOTE]: For now, all of the implememented learners fit the following
    # adapt signature. This might change in the future.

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
                scan_fn, (params, opt_state), jnp.arange(steps)
            )

            final_loss, final_metrics = self.inner_loss_fn(
                adapted_params, static, sample
            )
            inner_losses = append_final_results(inner_losses, final_loss)
            metrics = append_final_results(metrics, final_metrics)

            return adapted_params, inner_losses, metrics

        model = eqx.combine(params, static)
        context_params, context_static = eqx.partition(
            model, self.context_filter
        )

        adapted_params, inner_losses, metrics = eqx.filter_vmap(
            single_task, in_axes=(None, None, 0, None)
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


def learn(
    learner: AbstractMetaLearner,
    cfg: mtp.LearnerConfig,
    train_iterator_fn: Callable,
    test_iterator_fn: Callable,
    *,
    seed: int = 0,
):

    state = learner.init_state()
    update = eqx.filter_jit(learner.update)

    meta_losses = []
    metrics_list = []

    # [NOTE]: Both iterators must be initialized with the same seed.
    train_iterator = train_iterator_fn(batch_size=cfg.batch_size, seed=seed)
    test_iterator = test_iterator_fn(batch_size=cfg.batch_size, seed=seed)

    for step in range(cfg.outer_steps):
        train_batch = mtp.dataset.get_next(train_iterator)
        test_batch = mtp.dataset.get_next(test_iterator)

        state, meta_loss, metrics = update(state, train_batch, test_batch, cfg)

        if step % cfg.log_every_n == 0 or step == cfg.outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(meta_loss)

    meta_losses = jnp.stack(meta_losses)
    learned_model = eqx.combine(state.params, state.static)

    return learned_model, meta_losses, None
