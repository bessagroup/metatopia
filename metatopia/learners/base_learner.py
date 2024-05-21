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
from metatopia.utils import tree_mean, tree_l2_norm, merge_scan_with_final_outputs
from abc import abstractmethod

from equinox import AbstractClassVar

import optax


class AbstractMetaLearnerState(eqx.Module):
    """
    Base class for the state of a meta-learner. All meta-learners should inherit
    these attributes.
    """
    meta_params: PyTree
    meta_opt_state: PyTree
    n_steps: int


class AbstractMetaLearner(eqx.Module):
    params: PyTree
    static: PyTree
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    task_generator_fn: Callable
    learner_cfg: mtp.LearnerConfig
    log_every_n: int | None
    preprocess_sample_fn: Callable = lambda sam, : x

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

        self.params, self.static = eqx.partition(model, eqx.is_array)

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
            self, init_params: PyTree, sample: Any,
            inner_steps: int) -> Tuple[PyTree, jnp.ndarray, PyTree]:
        """
        Performs a prescribed number of inner optisation on a batch of tasks
        and returns the adapted parameters.   
        """
        # Initialise the inner optimiser
        opt_state = self.inner_opt.init(init_params)

        # Preprocess the input sample (calculate reference values etc.)
        sample = self.preprocess_sample_fn(sample)

        def scan_fn(carry, _):
            params, opt_state = carry

            (loss, logs), grads = eqx.filter_value_and_grad(
                self.inner_loss_fn, has_aux=True)(params, self.static, sample)

            updates, opt_state = self.inner_opt.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            # Loss and aux are accumulated
            return (params, opt_state), (loss, logs)

        init_carry = (init_params, opt_state)

        (adapted_params, _), (inner_losses,
                              logs) = eqxi.scan(scan_fn,
                                                init_carry,
                                                None,
                                                length=inner_steps,
                                                kind='checkpointed')
        # Calculate the final metrics
        final_loss, final_logs = self.inner_loss_fn(adapted_params,
                                                    self.static, sample)

        inner_losses = merge_scan_with_final_outputs(inner_losses, final_loss)
        logs = merge_scan_with_final_outputs(logs, final_logs)

        return adapted_params, inner_losses, logs

    def adapt(self, params: PyTree, batch: Any, inner_steps: int):
        """
        Adapt the model to a single task and return the adapted parameters.
        """
        adapted_params, inner_losses, logs = eqx.filter_vmap(
            self.adapt_single_task, in_axes=(None, 0, None))(params, batch,
                                                             inner_steps)

        return adapted_params, inner_losses, logs

    def batched_meta_loss(self, params, batch):
        """
        Here, we assume multiple params and corresponding samples
        """

        def _outer_loss(params, sample):
            sample = self.preprocess_sample_fn(sample)
            loss, _ = self.outer_loss_fn(params, self.static, sample)
            return loss

        return eqx.filter_vmap(_outer_loss)(params, batch)

    @abstractmethod
    def initialise_learner_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        pass

    # This should be an abstract method - for now it's just done for MAML
    @abstractmethod
    def get_update_fn(self):
        """
        Returns the update function for the meta-learner. Must be compatible
        with jax.lax.scan.
        """
        pass


def learn(learner: AbstractMetaLearner, key: jnp.ndarray):
    init_key, data_key = jr.split(key, 2)
    init_state = learner.initialise_learner_state(init_key)
    update_fn = learner.get_update_fn()

    outer_steps = learner.learner_cfg.outer_steps

    (final_state, key), (meta_losses, metrics) = eqxi.scan(update_fn,
                                                           init=(init_state,
                                                                 data_key),
                                                           xs=None,
                                                           length=outer_steps,
                                                           kind='checkpointed')

    # Calculate the final metrics
    final_meta_losses, final_metrics = update_fn((final_state, key), None)[1]
    meta_losses = merge_scan_with_final_outputs(meta_losses, final_meta_losses)
    metrics = merge_scan_with_final_outputs(metrics, final_metrics)

    return final_state.meta_params, meta_losses, metrics
