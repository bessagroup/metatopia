"""
Module description
"""

# Modules
# =============================================================================
import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
import jax.random as jr
import jax
from jax import Array
from functools import partial
from jaxtyping import PyTree
from typing import Callable, Any, Tuple
from equinox import AbstractVar

import metatopia as mtp
from abc import abstractmethod
import optax

# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "WIP"
# =============================================================================


class AbstractMetaModel(eqx.Module, strict=True):
    """
    Meta model consists of a base model, inner and outer loss functions, and
    optionally, filter functions which are used to partition the model into
    context (task-specific) and shared (meta) parameters.
    """

    model: AbstractVar[eqx.Module]

    def __call__(self, x):
        return self.model(x)


class SimpleMetaModel(AbstractMetaModel, strict=True):
    """
    A simple meta-model that does not require any filter functions.
    """

    model: eqx.Module
    partition_filter: Callable = eqx.is_array

    def partition(self):
        return eqx.partition(self, self.partition_filter)

    def __call__(self, x):
        return self.model(x)


class ContextMetaModel(AbstractMetaModel, strict=True):
    """
    A meta-model with additional functions which allow
    """

    model: eqx.Module
    context_filter: Callable
    shared_filter: Callable

    def partition_context(self):
        return eqx.partition(self, self.context_filter)

    def partition_shared(self):
        return eqx.partition(self, self.shared_filter)

    def __call__(self, x):
        return self.model(x)


class AbstractMetaLearnerState(eqx.Module, strict=True):
    """
    Base class for the state of a meta-learner.
    """

    params: AbstractVar[PyTree]
    static: AbstractVar[PyTree]
    opt_state: AbstractVar[optax.OptState]


class AbstractMetaLearner(eqx.Module, strict=True):
    meta_model: AbstractVar[AbstractMetaModel]

    inner_opt: AbstractVar[optax.GradientTransformation]
    meta_opt: AbstractVar[optax.GradientTransformation]

    inner_loss_fn: AbstractVar[Callable]
    outer_loss_fn: AbstractVar[Callable]

    @abstractmethod
    def init_state(self) -> AbstractMetaLearnerState:
        """
        Returns the initial state for the meta-learner.
        """

    @abstractmethod
    def adapt(
        self, params, static, batch, steps
    ) -> Tuple[PyTree, jax.Array, PyTree]:
        """
        Returns the adapted parameters, inner losses and metrics for given initial parameters.
        """

    @abstractmethod
    def update(
        self,
        state: AbstractMetaLearnerState,
        batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """
        pass

    def adapt_and_evaluate(
        self,
        params: PyTree,
        static: PyTree,
        train_batch: Any,
        test_batch: Any,
        steps: int,
    ) -> Tuple[PyTree, jax.Array, PyTree]:
        """
        Given a batch of tasks, this function adapts the meta_model parameters
        based on the inner loss function and evaluates the outer loss function
        on all tasks in the batch.
        """
        adapted_params, _, metrics = self.adapt(
            params, static, train_batch, steps
        )

        losses, metrics = eqx.filter_vmap(
            self.outer_loss_fn, in_axes=(0, None, 0)
        )(params, static, test_batch)

        return adapted_params, losses, metrics


# class AbstractCompositeMetaLearner(eqx.Module, strict=True):
#     """
#     Composite meta-learner applies a specific update scheme, like CAVIA
#     to the base meta-learner.
#     """

#     base_learner: AbstractVar[AbstractMetaLearner]

#     @abstractmethod
#     def update(
#         self,
#         state: AbstractMetaLearnerState,
#         batch: Any,
#         cfg: mtp.LearnerConfig,
#     ):
#         """
#         Returns an updated meta learner state given the meta-batch.
#         """
#         pass


# def CAVIA(AbstractCompositeMetaLearner):
#     def up


def learn(
    learner: AbstractMetaLearner,
    cfg: mtp.LearnerConfig,
    task_iterator_fn: Callable,
    *,
    seed: int = 0,
):

    state = learner.init_state()
    update = eqx.filter_jit(learner.update)

    meta_losses = []
    iterator = task_iterator_fn(batch_size=cfg.batch_size, seed=seed)

    for step, batch in zip(range(cfg.outer_steps), iterator):
        state, meta_loss, metrics = update(state, batch, cfg)

        if step % 1000 == 0 or step == cfg.outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(meta_loss)

    meta_losses = jnp.stack(meta_losses)
    learned_model = eqx.combine(state.params, state.static)

    return learned_model, meta_losses
