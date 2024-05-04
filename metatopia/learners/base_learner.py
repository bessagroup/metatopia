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
from metatopia.utils import tree_mean, tree_l2_norm
from abc import abstractmethod

import optax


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

    def _adapt_single_task(self, params: PyTree, sample: Any,
                           inner_steps: int):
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
                              metrics) = jax.lax.scan(scan_fn, init_carry,
                                                      jnp.arange(inner_steps))

        return adapted_params, loss_history, metrics

    def adapt(self, params: PyTree, batch: Any, inner_steps: int):
        """
        Adapt the model to a single task and return the adapted parameters.
        """
        adapted_params, loss_history, metrics = eqx.filter_vmap(
            self._adapt_single_task, in_axes=(None, 0, None))(params, batch,
                                                              inner_steps)
        return adapted_params, loss_history, metrics

    # def multi_task_loss(self, params, batch):
    #     """
    #     Here, we assume multiple params and corresponding samples
    #     """

    #     def _outer_loss_wrapper(params, sample):
    #         sample = self.preprocess_sample_fn(sample)
    #         loss, _ = self.outer_loss_fn(params, self.static, sample)
    #         return loss

    #     return eqx.filter_vmap(_outer_loss_wrapper)(params, batch)

    # def single_task_loss_and_grad(self, init_params, train_sample, test_sample,
    #                               inner_steps):
    #     """
    #     Adapt the meta-learner to a single task and evaluate the loss and gradient
    #     on a test sample. This is used in MAML-like algorithms.

    #     THIS NEEDS TO BE INVESTIGATED MORE FOR INRs
    #     """
    #     test_sample = self.preprocess_sample_fn(test_sample)
    #     train_sample = self.preprocess_sample_fn(train_sample)

    #     def task_rollout_and_eval(init_params):
    #         adapted_params, losses, metrics = self.single_task_rollout(
    #             init_params, train_sample, inner_steps)

    #         # NOTE: In INRs, should we evaluate on the same sample?
    #         meta_loss, _ = self.outer_loss_fn(adapted_params, self.static,
    #                                           test_sample)

    #         return meta_loss, metrics

    #     (meta_loss,
    #      metrics), meta_grad = jax.value_and_grad(task_rollout_and_eval,
    #                                               has_aux=True)(init_params)

    #     return meta_loss, meta_grad, metrics

    # def multi_task_loss_and_grad(self, init_params, batch, inner_steps):
    #     """
    #     Evaluates the meta-learner loss and gradient on a batch of tasks.
    #     """
    #     train_batch, test_batch = batch
    #     meta_losses, meta_grads, metrics = eqx.filter_vmap(
    #         self.single_task_loss_and_grad,
    #         in_axes=(None, 0, 0, None))(init_params, train_batch, test_batch,
    #                                     inner_steps)

    #     meta_loss = tree_mean(meta_losses, axis=0)
    #     meta_grad = tree_mean(meta_grads, axis=0)

    #     # Normaliz

    #     # NOTE: Metrics are not reduced
    #     return meta_loss, meta_grad, metrics

    @abstractmethod
    def initialise_learner_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        pass

    # This should be an abstract method - for now it's just done for MAML
    @abstractmethod
    def update(self, state, key):
        """
        Updates the model meta-parameters based on the current learner state and a 
        random key (used for generating random tasks).
        """
        pass


# @eqx.filter_jit
def learn(learner: AbstractMetaLearner, key: jnp.ndarray):
    init_key, data_key = jr.split(key, 2)
    init_state = learner.initialise_learner_state(init_key)

    def update_fn(carry, _):
        state, key = carry
        return learner.update(state, key)

    (final_state,
     key), (meta_losses,
            metrics) = jax.lax.scan(update_fn,
                                    init=(init_state, data_key),
                                    xs=None,
                                    length=learner.learner_cfg.outer_steps)

    return final_state.meta_params, meta_losses, metrics
