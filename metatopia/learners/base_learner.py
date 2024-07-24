"""
Module description
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Union

import equinox as eqx
import jax.numpy as jnp
import optax
from equinox import AbstractVar
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.utils import tree_stack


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

    def adapt_and_evaluate(
        self, params, static, adapt_batch, evaluate_batch, steps
    ):
        model = eqx.combine(params, static)
        c_params, c_static = eqx.partition(model, self.context_filter)

        (adapted_params, adapted_static), inner_losses, inner_metrics = (
            self.adapt(c_params, c_static, adapt_batch, steps)
        )

        outer_losses, outer_metrics = eqx.filter_vmap(
            self.outer_loss_fn, in_axes=(0, None, 0)
        )(adapted_params, adapted_static, evaluate_batch)

        return (
            (adapted_params, adapted_static),
            (inner_losses, outer_losses),
            (inner_metrics, outer_metrics),
        )

    @abstractmethod
    def update(
        self,
        state: AbstractMetaLearnerState,
        train_batch: Any,
        validation_batch: Any,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        pass


def learn(
    learner: AbstractMetaLearner,
    train_iterator_fn: Callable,
    validation_iterator_fn: Callable,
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
            state, train_batch, validation_batch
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
