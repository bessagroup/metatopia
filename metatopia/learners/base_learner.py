"""
Module description
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optax
from equinox import AbstractVar
from jaxtyping import PyTree

import metatopia as mtp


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

    name: AbstractVar[str]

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
        Returns the adapted parameters, inner losses and metrics for
        given initial parameters.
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
        batch: Any,
        steps: int,
    ) -> Tuple[PyTree, jax.Array, PyTree]:
        """
        Given a batch of tasks, this function adapts the meta_model parameters
        based on the inner loss function and evaluates the outer loss function
        on all tasks in the batch.
        """
        adapted_params, *_ = self.adapt(params, static, batch, steps)

        losses, metrics = eqx.filter_vmap(
            self.outer_loss_fn, in_axes=(0, None, 0)
        )(adapted_params, static, batch)

        return adapted_params, losses, metrics


class AbstractContextMetaLearner(eqx.Module, strict=True):
    base_learner: AbstractVar[AbstractMetaLearner]
    shared_filter: AbstractVar[Callable]
    context_filter: AbstractVar[Callable]

    name: AbstractVar[str]

    @property
    def model(self):
        return self.base_learner.model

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

    @abstractmethod
    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        pass

    @abstractmethod
    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        pass

    @abstractmethod
    def update(
        self,
        state: AbstractMetaLearnerState,
        batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        pass


def learn(
    learner: AbstractMetaLearner,
    cfg: mtp.LearnerConfig,
    task_iterator_fn: Callable,
    batch_postprocess_fn: Callable = None,
    *,
    seed: int = 0,
):

    state = learner.init_state()
    update = eqx.filter_jit(learner.update)

    meta_losses = []
    metrics_list = []
    iterator = task_iterator_fn(batch_size=cfg.batch_size, seed=seed)

    for step in range(cfg.outer_steps):
        batch = mtp.dataset.get_next(iterator)
        if batch_postprocess_fn is not None:
            batch = batch_postprocess_fn(batch)

        state, meta_loss, metrics = update(state, batch, cfg)

        if step % cfg.log_every_n == 0 or step == cfg.outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(meta_loss)
        # metrics_list.append(metrics)

    if meta_losses:
        meta_losses = jnp.stack(meta_losses)
    else:
        meta_losses = jnp.array([])
    # metrics = jtu.tree_map(lambda e: jnp.stack(e), *metrics_list)

    learned_model = eqx.combine(state.params, state.static)

    return learned_model, meta_losses, None
