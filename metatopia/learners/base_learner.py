import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
import jax.random as jr
import jax
from functools import partial
from jaxtyping import PyTree
from typing import NamedTuple, Callable, Any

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
    init_params: PyTree
    static: PyTree
    inner_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    task_generator_fn: Callable
    learner_cfg: mtp.LearnerConfig
    log_every_n: int | None
    preprocess_sample_fn: Callable = lambda x: x

    def __init__(self,
                 init_params: PyTree,
                 static: PyTree,
                 inner_opt: optax.GradientTransformation,
                 meta_opt: optax.GradientTransformation,
                 inner_loss_fn: Callable,
                 outer_loss_fn: Callable,
                 task_generator_fn: Callable,
                 learner_cfg: mtp.LearnerConfig,
                 log_every_n: int | None = None,
                 preprocess_sample_fn: Callable = None):

        self.init_params = init_params
        self.static = static

        # Convert the opts to operate on PyTrees
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)

        if preprocess_sample_fn is None:
            self.preprocess_sample_fn = lambda sample: sample
        else:
            self.preprocess_sample_fn = preprocess_sample_fn

        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn

        self.task_generator_fn = task_generator_fn
        self.learner_cfg = learner_cfg
        self.log_every_n = log_every_n

    def adapt_single_task(self, params: PyTree, sample: Any, inner_steps: int):
        """
        Performs a prescribed number of inner optisation on a batch of tasks
        and returns the adapted parameters.   
        """

        # Initialise the inner opt
        opt_state = self.inner_opt.init(params)

        # Preprocess the sample
        sample = self.preprocess_sample_fn(sample)

        def scan_fn(carry, _):
            params, opt_state = carry
            (loss,
             aux), grads = eqx.filter_value_and_grad(self.inner_loss_fn,
                                                     has_aux=True)(params,
                                                                   self.static,
                                                                   sample)

            updates, new_opt_state = self.inner_opt.update(grads, opt_state)
            new_params = eqx.apply_updates(params, updates)

            # Loss and aux are accumulated
            return (new_params, new_opt_state), (loss, aux)

        init_carry = (params, opt_state)

        (adapted_params, _), (loss_history,
                              metrics) = jax.lax.scan(scan_fn,
                                                      init_carry,
                                                      None,
                                                      length=inner_steps)
        # Calculate the final metrics
        final_loss, final_aux = self.inner_loss_fn(adapted_params, self.static,
                                                   sample)

        loss_history = merge_scan_with_final_outputs(loss_history, final_loss)
        metrics = merge_scan_with_final_outputs(metrics, final_aux)

        return adapted_params, loss_history, metrics

    def adapt(self, params: PyTree, batch: Any, inner_steps: int):
        """
        Adapt the model to a single task and return the adapted parameters.
        """
        adapted_params, loss_history, metrics = eqx.filter_vmap(
            self.adapt_single_task, in_axes=(None, 0, None))(params, batch,
                                                             inner_steps)

        return adapted_params, loss_history, metrics

    def multi_task_loss(self, params, batch):
        """
        Here, we assume multiple params and corresponding samples
        """

        def _outer_loss_wrapper(params, sample):
            sample = self.preprocess_sample_fn(sample)
            loss, _ = self.outer_loss_fn(params, self.static, sample)
            return loss

        return eqx.filter_vmap(_outer_loss_wrapper)(params, batch)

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

    (final_state, key), (meta_losses,
                         metrics) = jax.lax.scan(update_fn,
                                                 init=(init_state, data_key),
                                                 xs=None,
                                                 length=outer_steps)

    # Calculate the final metrics
    final_meta_losses, final_metrics = update_fn((final_state, key), None)[1]
    meta_losses = merge_scan_with_final_outputs(meta_losses, final_meta_losses)
    metrics = merge_scan_with_final_outputs(metrics, final_metrics)

    return final_state.meta_params, meta_losses, metrics
