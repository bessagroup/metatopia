"""
Module description
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Union

import equinox as eqx
import jax.numpy as jnp
import jax.tree as jt
import optax
from equinox import AbstractVar
from jaxtyping import PyTree

import metatopia as mtp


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
        test_batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        pass


def learn(
    learner: AbstractMetaLearner,
    cfg: mtp.LearnerConfig,
    train_iterator_fn: Callable,
    test_iterator_fn: Callable,
):

    state = learner.init_state()
    update = eqx.filter_jit(learner.update)

    meta_losses = []
    metrics_list = []

    # [NOTE]: Both iterators must be initialized with the same seed.
    train_iterator = train_iterator_fn(batch_size=cfg.batch_size)
    test_iterator = test_iterator_fn(batch_size=cfg.batch_size)

    for step in range(cfg.outer_steps):
        train_batch = mtp.dataset.get_next(train_iterator)
        test_batch = mtp.dataset.get_next(test_iterator)

        state, meta_loss, metrics = update(state, train_batch, test_batch, cfg)

        if step % cfg.log_every_n == 0 or step == cfg.outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(meta_loss)
        metrics_list.append(metrics)

    def tree_stack(trees):
        return jt.map(lambda *v: jnp.stack(v), *trees)

    metrics = tree_stack(metrics_list)
    meta_losses = jnp.stack(meta_losses)
    learned_model = eqx.combine(state.params, state.static)

    return learned_model, meta_losses, None
