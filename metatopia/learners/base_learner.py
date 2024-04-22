import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable, Any

import metatopia as mtp
from metatopia.utils import tree_mean, tree_l2_norm
from abc import abstractmethod

import optax
import optimistix as optx


class AbstractMetaLearner(eqx.Module):
    params: PyTree
    static: PyTree
    inner_opt: optx.AbstractMinimiser
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    task_generator_fn: Callable
    learner_cfg: mtp.LearnerConfig
    log_every_n: int | None
    preprocess_sample_fn: Callable = lambda x: x

    def __init__(self,
                 params: PyTree,
                 static: PyTree,
                 inner_opt: optx.AbstractMinimiser,
                 meta_opt: optax.GradientTransformation,
                 inner_loss_fn: Callable,
                 outer_loss_fn: Callable,
                 task_generator_fn: Callable,
                 learner_cfg: mtp.LearnerConfig,
                 log_every_n: int | None = None,
                 preprocess_sample_fn: Callable = lambda sample: sample):

        self.params = params
        self.static = static
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.task_generator_fn = task_generator_fn
        self.learner_cfg = learner_cfg
        self.log_every_n = log_every_n
        self.preprocess_sample_fn = preprocess_sample_fn

    def single_task_rollout(self, init_params: PyTree, sample: Any,
                            inner_steps: int):
        """ 
        Performs a prescribed number of inner optimisation on a single task
        and returns the adapted parameters.
        """

        # Initialise the inner optimiser
        opt_state = self.inner_opt.init(init_params)

        # Preprocess the sample
        sample = self.preprocess_sample_fn(sample)

        def inner_scan_fn(carry, x):
            params, opt_state = carry

            (loss,
             metrics), grads = jax.value_and_grad(self.inner_loss_fn,
                                                  has_aux=True)(params,
                                                                self.static,
                                                                sample)
            # Apply the updates
            updates, opt_state = self.inner_opt.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            return (params, opt_state), metrics

        (adapted_params,
         opt_state), metrics = jax.lax.scan(inner_scan_fn,
                                            (init_params, opt_state),
                                            jnp.arange(inner_steps))

        return adapted_params, metrics

    def multi_task_rollout(self, init_params, batch, inner_steps):
        """
        Performs a prescribed number of inner optimisation steps on a batch of tasks
        and returns the adapted parameters.
        """
        # Map over the batch
        adapted_params, metrics = eqx.filter_vmap(self.single_task_rollout,
                                                  in_axes=(None, 0,
                                                           None))(init_params,
                                                                  batch,
                                                                  inner_steps)

        return adapted_params, metrics

    def multi_task_loss(self, params, batch):
        """
        Here, we assume multiple params and corresponding samples
        """

        def _outer_loss_wrapper(params, sample):
            sample = self.preprocess_sample_fn(sample)
            loss, _ = self.outer_loss_fn(params, self.static, sample)
            return loss

        return eqx.filter_vmap(_outer_loss_wrapper)(params, batch)

    def single_task_loss_and_grad(self, init_params, train_sample, test_sample,
                                  inner_steps):
        """
        Adapt the meta-learner to a single task and evaluate the loss and gradient
        on a test sample. This is used in MAML-like algorithms.

        THIS NEEDS TO BE INVESTIGATED MORE FOR INRs
        """
        test_sample = self.preprocess_sample_fn(test_sample)
        train_sample = self.preprocess_sample_fn(train_sample)

        def task_rollout_and_eval(init_params):
            adapted_params, metrics = self.single_task_rollout(
                init_params, train_sample, inner_steps)

            # NOTE: In INRs, should we evaluate on the same sample?
            meta_loss, _ = self.outer_loss_fn(adapted_params, self.static,
                                              test_sample)

            return meta_loss, metrics

        (meta_loss,
         metrics), meta_grad = jax.value_and_grad(task_rollout_and_eval,
                                                  has_aux=True)(init_params)

        return meta_loss, meta_grad, metrics

    def multi_task_loss_and_grad(self, init_params, batch, inner_steps):
        """
        Evaluates the meta-learner loss and gradient on a batch of tasks.
        """
        train_batch, test_batch = batch
        meta_losses, meta_grads, metrics = eqx.filter_vmap(
            self.single_task_loss_and_grad,
            in_axes=(None, 0, 0, None))(init_params, train_batch, test_batch,
                                        inner_steps)

        meta_loss = tree_mean(meta_losses, axis=0)

        # [NOTE] Normalizing the gradients - does this make sense?
        # meta_grad_norm = tree_l2_norm(meta_grads, False)
        # meta_grads = jtu.tree_map(lambda l: l / (meta_grad_norm + 1e-6),
        #                           meta_grads)

        meta_grad = tree_mean(meta_grads, axis=0)

        # Normaliz

        # NOTE: Metrics are not reduced
        return meta_loss, meta_grad, metrics

    # This should be an abstract method - for now it's just done for MAML
    @abstractmethod
    def get_update_fn(self):
        """
        Returns the specific update function for the meta-learner.
        """
        pass

    def __call__(self, key):
        """
        The key used here controls the task generation process. 
        """
        update_fn = self.get_update_fn()

        # Initialize the meta-optimiser
        meta_opt_state = self.meta_opt.init(self.params)

        (_, meta_params, meta_opt_state,
         key), (meta_losses,
                metrics) = jax.lax.scan(update_fn,
                                        init=(0, self.params, meta_opt_state,
                                              key),
                                        xs=None,
                                        length=self.learner_cfg.outer_steps)

        return meta_params, meta_losses, metrics
