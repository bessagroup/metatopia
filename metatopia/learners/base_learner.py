"""
Module description
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Tuple, Union

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optax
from equinox import AbstractVar
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import append_final_results, tree_stack


AxisSpec = Union[bool, Callable[[Any], bool]]

# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "Stable"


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

    cfg: Any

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

    def adapt(
        self,
        params: PyTree,
        static: PyTree,
        batch: Any,
        hyperparams: PyTree,
        steps: int,
        first_order: bool = False,
        use_grad_checkpointing: bool = False,
    ) -> Tuple[PyTree, jax.Array, PyTree]:
        """
        Inputs to this function should represent the shared parameters/static
        of the model.
        """

        def _adapt(
            params: PyTree,
            static: PyTree,
            sample: Any,
            hyperparams: PyTree,
            steps: int,
        ):
            """
            Single task adaptation.
            """

            def scan_fn(carry, _):
                params, opt_state, hyperparams = carry
                (loss, aux), grads = jax.value_and_grad(
                    self.inner_loss_fn, has_aux=True
                )(params, static, sample, hyperparams)

                metrics, hyperparams = aux

                if first_order:
                    # Used for first-order MAML
                    grads = jax.lax.stop_gradient(grads)

                updates, opt_state = self.inner_opt.update(grads, opt_state)
                params = eqx.apply_updates(params, updates)

                return (params, opt_state, hyperparams), (loss, metrics)

            opt_state = self.inner_opt.init(params)

            (adapted_params, _, adapted_hyperparams), (
                inner_losses,
                metrics,
            ) = eqxi.scan(
                scan_fn,
                (params, opt_state, hyperparams),
                jnp.arange(steps),
                kind=("checkpoint" if use_grad_checkpointing else "lax"),
            )

            final_loss, final_aux = self.inner_loss_fn(
                adapted_params, static, sample, adapted_hyperparams
            )

            final_metrics, _ = final_aux

            # Calculate the final loss and metrics.
            inner_losses = append_final_results(inner_losses, final_loss)
            metrics = append_final_results(metrics, final_metrics)

            return adapted_params, inner_losses, metrics, adapted_hyperparams

        # vmap only over the batch dimension
        adapted_params, inner_losses, metrics, adapted_hyperparams = (
            eqx.filter_vmap(_adapt, in_axes=(None, None, 0, None, None))(
                params, static, batch, hyperparams, steps
            )
        )

        return (
            (adapted_params, static),
            inner_losses,
            metrics,
            adapted_hyperparams,
        )

    def adapt_and_evaluate(
        self,
        params,
        static,
        adapt_batch,
        evaluate_batch,
        hyperparams,
        steps,
    ):
        model = eqx.combine(params, static)
        c_params, c_static = eqx.partition(model, self.context_filter)

        (
            (adapted_params, adapted_static),
            inner_losses,
            inner_metrics,
            adapted_hyperparams,
        ) = self.adapt(c_params, c_static, adapt_batch, hyperparams, steps)

        outer_losses, outer_metrics = eqx.filter_vmap(
            self.outer_loss_fn, in_axes=(0, None, 0, 0)
        )(adapted_params, adapted_static, evaluate_batch, adapted_hyperparams)

        return (
            (adapted_params, adapted_static),
            (inner_losses, outer_losses),
            (inner_metrics, outer_metrics),
            adapted_hyperparams,
        )

    @abstractmethod
    def update(
        self,
        state: AbstractMetaLearnerState,
        train_batch: Any,
        validation_batch: Any,
        init_hyperparams: Callable,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        pass


def learn(
    learner: AbstractMetaLearner,
    train_iterator_fn: Callable,
    validation_iterator_fn: Callable,
    init_hyperparams: Callable,
):

    batch_size = learner.cfg.batch_size
    outer_steps = learner.cfg.outer_steps

    state = learner.init_state()
    update = eqx.filter_jit(learner.update)

    meta_losses = []
    metrics_list = []

    # [NOTE]: Both iterators must be initialized with the same seed.
    train_iterator = train_iterator_fn(batch_size=batch_size)
    validation_iterator = validation_iterator_fn(batch_size=batch_size)

    log_every_n = max(1, outer_steps // 10)
    log_every_n = 100

    for step in range(outer_steps):
        train_batch = mtp.dataset.get_next(train_iterator)
        validation_batch = mtp.dataset.get_next(validation_iterator)

        state, meta_loss, metrics = update(
            state, train_batch, validation_batch, init_hyperparams
        )

        if step == 0 or step % log_every_n == 0 or step == outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(meta_loss)
        metrics_list.append(metrics)

    if metrics_list:
        metrics = tree_stack(metrics_list)

    if meta_losses:
        meta_losses = jnp.stack(meta_losses)

    learned_model = eqx.combine(state.params, state.static)

    return learned_model, meta_losses, metrics
