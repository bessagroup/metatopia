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
from functools import partial
from jaxtyping import PyTree
from typing import NamedTuple, Callable, Any, Tuple

import metatopia as mtp
from metatopia.utils import append_final_results
from abc import abstractmethod
import optax

# Authorship and Credits
# =============================================================================
__author__ = 'Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)'
__credits__ = ['Igor Kuszczak']
__status__ = 'WIP'
# =============================================================================


class AbstractMetaLearnerState(eqx.Module):
    """
    Base class for the state of a meta-learner. All meta-learners should inherit
    these attributes.
    """
    params: PyTree
    static: PyTree
    opt_state: PyTree
    n_steps: jax.Array


class AbstractMetaLearner(eqx.Module):
    model: eqx.Module
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    task_generator_fn: Callable
    learner_cfg: mtp.LearnerConfig
    log_every_n: int | None
    preprocess_sample_fn: Callable | None = None

    def __init__(self,
                 model: eqx.Module,
                 inner_opt: optax.GradientTransformation,
                 meta_opt: optax.GradientTransformation,
                 inner_loss_fn: Callable,
                 outer_loss_fn: Callable,
                 task_generator_fn: Callable,
                 learner_cfg: mtp.LearnerConfig,
                 log_every_n: int | None = None,
                 preprocess_sample_fn: Callable | None = None):

        self.model = model

        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

        if preprocess_sample_fn is None:
            self.preprocess_sample_fn = lambda sample: sample
        else:
            self.preprocess_sample_fn = preprocess_sample_fn

        self.task_generator_fn = task_generator_fn
        self.learner_cfg = learner_cfg
        self.log_every_n = log_every_n

    def adapt_single_task(
            self, params: PyTree, static: PyTree, sample: Any,
            inner_steps: int) -> Tuple[PyTree, jnp.ndarray, PyTree]:
        """
        This function adapts the meta_model parameters based on a single task
        using the inner optimizer. It iteratively applies gradient
        updates to the meta_model parameters for a number of steps defined by
        inner_steps.
        """
        # Initialise the inner optimiser and preprocess the sample
        opt_state = self.inner_opt.init(params)
        sample = self.preprocess_sample_fn(sample)

        def scan_fn(carry, _):
            params, opt_state = carry
            model = eqx.combine(params, static)

            (loss,
             logs), grads = eqx.filter_value_and_grad(self.inner_loss_fn,
                                                      has_aux=True)(model,
                                                                    sample)

            updates, opt_state = self.inner_opt.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            # Loss and aux are accumulated
            return (params, opt_state), (loss, logs)

        init_carry = (params, opt_state)

        (adapted_params, _), (inner_losses,
                              logs) = jax.lax.scan(scan_fn,
                                                   init_carry,
                                                   None,
                                                   length=inner_steps)
        # Calculate the final metrics
        adapted_model = eqx.combine(adapted_params, static)

        final_loss, final_logs = self.inner_loss_fn(adapted_model, sample)
        inner_losses = append_final_results(inner_losses, final_loss)
        logs = append_final_results(logs, final_logs)

        return adapted_params, inner_losses, logs

    def adapt(self, params: PyTree, static: PyTree, batch: Any,
              inner_steps: int):
        """
        A vectorized version of adapt_single_task which handles batches
        of tasks simultaneously.
        """
        adapted_params, inner_losses, logs = eqx.filter_vmap(
            self.adapt_single_task,
            in_axes=(None, None, 0, None))(params, static, batch, inner_steps)

        return adapted_params, inner_losses, logs

    def evaluate_single_task(self, params, static, sample):
        """
        Evaluate the meta loss on a batch of params and corresponding
        tasks. Typically used with the adapt method to evaluate the meta
        loss on adapted params.
        """
        sample = self.preprocess_sample_fn(sample)
        model = eqx.combine(params, static)
        loss, _ = self.outer_loss_fn(model, sample)
        return loss

    def evaluate(self, params, static, batch):
        """
        Evaluate the meta loss on a batch of params and corresponding
        tasks. Typically used with the adapt method to evaluate the meta
        loss on adapted params.
        """
        return eqx.filter_vmap(self.evaluate_single_task)(params, static,
                                                          batch)

    @abstractmethod
    def initialise_learner_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        pass

    # This should be an abstract method - for now it's just done for MAML
    @abstractmethod
    def get_update_fn(self, static_state):
        """
        Returns the update function for the meta-learner that is compatible
        with jax.lax.scan.
        """
        pass


def learn(learner: AbstractMetaLearner, key: jnp.ndarray):
    init_key, data_key = jr.split(key, 2)
    init_state = learner.initialise_learner_state(init_key)

    dynamic_init_state, static_state = eqx.partition(init_state, eqx.is_array)
    update_fn = learner.get_update_fn(static_state)

    outer_steps = learner.learner_cfg.outer_steps

    (dynamic_final_state,
     key), (meta_losses, metrics) = jax.lax.scan(update_fn,
                                                 init=(dynamic_init_state,
                                                       data_key),
                                                 xs=None,
                                                 length=outer_steps)

    # Calculate the final metrics
    final_meta_losses, final_metrics = update_fn((dynamic_final_state, key),
                                                 None)[1]
    meta_losses = append_final_results(meta_losses, final_meta_losses)
    metrics = append_final_results(metrics, final_metrics)

    final_state = eqx.combine(static_state, dynamic_final_state)

    # Update the model with the final state
    learned_model = eqx.combine(final_state.params, final_state.static)

    return learned_model, meta_losses, metrics
