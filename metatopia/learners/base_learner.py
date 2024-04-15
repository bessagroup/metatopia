import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable

import metatopia as mtp
from metatopia.utils import tree_mean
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
    task_generator: mtp.TaskGenerator
    learner_cfg: mtp.LearnerConfig
    log_every_n: int | None
    sample_preprocess_fn: Callable = lambda x: x

    def __init__(self, params: PyTree, static: PyTree,
                 inner_opt: optx.AbstractMinimiser,
                 meta_opt: optax.GradientTransformation,
                 inner_loss_fn: Callable,
                 outer_loss_fn: Callable,
                 task_generator: mtp.TaskGenerator,
                 learner_cfg: mtp.LearnerConfig,
                 log_every_n: int | None = None,
                 sample_preprocess_fn: Callable = lambda x: x):
        self.params = params
        self.static = static
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.task_generator = task_generator
        self.learner_cfg = learner_cfg
        self.log_every_n = log_every_n
        self.sample_preprocess_fn = sample_preprocess_fn

    def single_task_rollout(self, init_params, sample):
        """ 
        Performs a prescribed number of inner optimisation stpes on a single task
        and returns the adapted parameters.

        Parameters
        ----------
        meta_params : _type_
            Meta-parameters of the model.
        sample : _type_
           Data sample from a single task instance.

        Returns
        -------
        _type_
            Adapted model parameters for a single task.
        """

        opt_state = self.inner_opt.init(init_params)

        def scan_fn(carry, x):
            params, opt_state, sample = carry 
            loss, grads = jax.value_and_grad(self.inner_loss_fn)(params,
                                                                 (self.static,
                                                                  sample))
            updates, opt_state = self.inner_opt.update(grads, opt_state)
            params = eqx.apply_updates(params, updates)

            return (params, opt_state, sample), loss
        
        (adapted_params, opt_state, sample), losses = jax.lax.scan(scan_fn, (init_params, opt_state, sample), jnp.arange(self.learner_cfg.inner_steps))
        return adapted_params

    def multi_task_rollout(self, meta_params, batch):
        """
        Performs a prescribed number of inner optimisation steps on a batch of tasks
        and returns the adapted parameters.

        Parameters
        ----------
        meta_params : _type_
            Meta-parameters of the model.
        batch : _type_
            Batch of task instances.

        Returns
        -------
        _type_
            Adapted model parameters for a batch of tasks.
        """
        adapted_params = eqx.filter_vmap(self.single_task_rollout,
                                         in_axes=(None, 0))(meta_params, batch)
        return adapted_params

    def multi_task_loss(self, params, batch):
        """
        Here, we assume multiple params and
        """

        def _outer_loss_wrapper(params, sample):
            sample = self.sample_preprocess_fn(sample)
            return self.outer_loss_fn(params, (self.static, sample))

        return eqx.filter_vmap(_outer_loss_wrapper)(params, batch)

    def single_task_loss_and_grad(self, meta_params, train_sample,
                                  test_sample):
        """
        Adapt the meta-learner to a single task and evaluate the loss and gradient
        on a test sample.

        Parameters
        ----------
        meta_params : _type_
            _description_
        train_sample : _type_
            _description_
        test_sample : _type_
            _description_
        """

        def task_rollout_and_eval(meta_params):
            adapted_params = self.single_task_rollout(meta_params,
                                                      train_sample)
            outer_loss = self.outer_loss_fn(adapted_params,
                                            (self.static, test_sample))
            return outer_loss

        meta_loss, meta_grad = eqx.filter_value_and_grad(
            task_rollout_and_eval)(meta_params)

        return meta_loss, meta_grad

    def multi_task_loss_and_grad(self, meta_params, batch):
        """
        Evaluates the meta-learner loss and gradient on a batch of tasks.
        """
        train_batch, test_batch = batch
        meta_losses, meta_grads = eqx.filter_vmap(
            self.single_task_loss_and_grad,
            in_axes=(None, 0, 0))(meta_params, train_batch, test_batch)
        meta_loss = tree_mean(meta_losses, axis=0)
        meta_grad = tree_mean(meta_grads, axis=0)
        return meta_loss, meta_grad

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
        meta_opt_state = self.meta_opt.init(self.params)

        (n_steps, meta_params, meta_opt_state,
         key), meta_losses = jax.lax.scan(update_fn,
                                          init=(0, self.params, meta_opt_state,
                                                key),
                                          xs=None,
                                          length=self.learner_cfg.outer_steps)

        return meta_params, meta_losses
