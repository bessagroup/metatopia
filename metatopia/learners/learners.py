import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import jax
from jaxtyping import PyTree
from typing import NamedTuple, Callable

import metatopia as mtp

import optax
import optimistix as optx
import inspect
from tree_utils import tree_mean, tree_add_scalar_mul, tree_l2_norm
from dataset import generate_sin_tasks
import time

jax.config.update("jax_enable_x64", True)


class LearnerConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    outer_steps: int


class DatasetConfig(NamedTuple):
    batch_size: int
    n_points: int
    generator_fn: Callable


def default_dataset_cfg():
    return DatasetConfig(batch_size=10,
                         n_points=10,
                         generator_fn=generate_sin_tasks)


def default_learner_cfg():
    return LearnerConfig(
        inner_lr=1e-2,
        outer_lr=1e-3,
        inner_steps=2,
        outer_steps=5_000,
    )


class TaskGenerator(eqx.Module):
    """
    Generates a batch of tasks for the meta-learner to train on.
    """
    batch_size: int
    n_points: int
    generator_fn: Callable

    def __call__(self, key: jr.PRNGKey):
        return self.generator_fn(self.batch_size, self.n_points, key=key)


class MetaLearner(eqx.Module):
    inner_opt: optx.AbstractMinimiser
    meta_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    task_generator: TaskGenerator
    learner_cfg: LearnerConfig

    params: PyTree
    static: PyTree

    def __init__(self, model, inner_opt, meta_opt, inner_loss_fn,
                 outer_loss_fn, task_generator, learner_cfg):

        self.inner_opt = inner_opt
        self.meta_opt = meta_opt
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.task_generator = task_generator
        self.learner_cfg = learner_cfg

        # Partition the predictive model into a set of parameters, and static arguments
        self.params, self.static = eqx.partition(model, eqx.is_inexact_array)

    def single_task_rollout(self, meta_params, sample):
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
        sol = optx.minimise(self.inner_loss_fn,
                            self.inner_opt,
                            meta_params,
                            args=(self.static, sample),
                            max_steps=self.learner_cfg.inner_steps,
                            throw=False,
                            adjoint=optx.RecursiveCheckpointAdjoint())
        return sol.value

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

        meta_loss, meta_grad = jax.value_and_grad(task_rollout_and_eval)(
            meta_params)
        return meta_loss, meta_grad

    def multi_task_loss_and_grad(self, meta_params, batch):
        """
        Evaluates the meta-learner loss and gradient on a batch of tasks.
        """
        train_batch, test_batch = batch
        meta_losses, meta_grads = jax.vmap(self.single_task_loss_and_grad,
                                           in_axes=(None, 0, 0))(meta_params,
                                                                 train_batch,
                                                                 test_batch)
        meta_loss = tree_mean(meta_losses, axis=0)
        meta_grad = tree_mean(meta_grads, axis=0)
        return meta_loss, meta_grad

    # This should be an abstract method - for now it's just done for MAML
    def get_update_fn(self):

        def update_fn(carry, _):
            # Written to be compatible with jax.lax.scan
            meta_params, meta_opt_state, key = carry
            # Split the key
            key, _ = jr.split(key, 2)
            # Generate a batch of tasks
            train_batch, test_batch = self.task_generator(key=key)
            # Get current meta loss and gradients
            meta_loss, meta_grad = self.multi_task_loss_and_grad(
                meta_params, (train_batch, test_batch))

            # Calculate the update
            updates, meta_opt_state = meta_opt.update(meta_grad,
                                                      meta_opt_state)
            # Apply the update
            meta_params = eqx.apply_updates(meta_params, updates)

            # Return the updated meta-parameters and key, and corresponding losses
            return (meta_params, meta_opt_state, key), meta_loss

        return update_fn

    def __call__(self, key):
        """
        The key used here controls the task generation process. 
        """
        update_fn = self.get_update_fn()
        meta_opt_state = self.meta_opt.init(self.params)

        # Training loop
        (meta_params, meta_opt_state,
         key), meta_losses = jax.lax.scan(update_fn,
                                          init=(self.params, meta_opt_state,
                                                key),
                                          xs=None,
                                          length=self.learner_cfg.outer_steps)
        # Return the final model and losses
        meta_model = eqx.combine(meta_params, self.static)
        return meta_model, meta_losses


###############################################################################
# Loss functions - these are all specific to the sinusoidal regression task.
###############################################################################


def mse_loss_fn(params, static, X, Y):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(X)
    return jnp.square(Y - pred).mean()


def inner_loss(model_params, args):
    static, sample = args
    X, Y = sample
    return mse_loss_fn(model_params, static, X, Y)


def outer_loss(model_params, args):
    static, sample = args
    X, Y = sample
    return mse_loss_fn(model_params, static, X, Y)


if __name__ == "__main__":

    learner_cfg = default_learner_cfg()
    dataset_cfg = default_dataset_cfg()
    key = jr.PRNGKey(0)

    model = mtp.models.get_simple_mlp_model(key=key)

    inner_opt = optx.GradientDescent(learning_rate=learner_cfg.inner_lr,
                                     rtol=1e-12,
                                     atol=1e-12)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    task_generator = TaskGenerator(batch_size=dataset_cfg.batch_size,
                                   n_points=dataset_cfg.n_points,
                                   generator_fn=generate_sin_tasks)

    learner = MetaLearner(model=model,
                          inner_loss_fn=inner_loss,
                          outer_loss_fn=outer_loss,
                          inner_opt=inner_opt,
                          task_generator=task_generator,
                          meta_opt=meta_opt,
                          learner_cfg=learner_cfg)

    mtp.logger.info(
        f"Starting a training loop with {learner_cfg.outer_steps} outer and {learner_cfg.inner_steps} inner steps."
    )
    t0 = time.time()
    learned_model, losses = learner(key)
    t1 = time.time()
    elapsed = t1 - t0

    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    from plot_utils import plot_meta_losses
    plot_meta_losses(losses)
