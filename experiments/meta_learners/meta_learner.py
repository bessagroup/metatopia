"""
implicit version of MAML
"""

import equinox as eqx
import optimistix as optx
import lineax as lx
import optax
import jax.random as jr
import jax.numpy as jnp
import jax
from jax import tree_util as jtu

from functools import partial
import time
import optimistix as optx

from plot_utils import plot_sinusoid_validation, plot_meta_losses

# NOTE: Debugging nans makes the code run 3 times slower! Use sparingly!
# jax.config.update("jax_debug_nans", True)
jax.config.update("jax_enable_x64", True)

# Local imports
from metatopia import (
    generate_sinusoids,
    generate_sin_tasks,
    create_simple_mlp_model,
    logger,
)

from tree_utils import tree_add_scalar_mul, tree_l2_norm, tree_mean
from typing import NamedTuple


class LearnerConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    inner_steps_val: int
    outer_steps: int
    batch_size: int
    batch_size_val: int
    n_points: int
    n_points_val: int
    regularization_strength: float
    algo_name: str


def default_cfg():
    return LearnerConfig(
        algo_name="Reptile",
        inner_lr=1e-2,
        outer_lr=1e-3,
        inner_steps=32,
        inner_steps_val=32,
        outer_steps=4_000,
        batch_size=10,
        batch_size_val=100,
        n_points=10,
        n_points_val=10,
        regularization_strength=0.0,
    )


def main(cfg: LearnerConfig = default_cfg()):
    # Unpack the configuration parameters
    inner_steps = cfg.inner_steps
    outer_steps = cfg.outer_steps
    batch_size = cfg.batch_size
    n_points = cfg.n_points
    n_points_val = cfg.n_points_val
    regularization_strength = cfg.regularization_strength
    inner_steps_val = cfg.inner_steps_val
    batch_size_val = cfg.batch_size_val
    algo_name = cfg.algo_name

    # Define the inner and outer (meta) optimizers
    # NOTE: Don't set the init to default adam, it doesn't work because
    # of a default setting in optax (eps_root=0.0)!!

    # Inner-loop optimizer
    inner_opt = optx.GradientDescent(learning_rate=cfg.inner_lr,
                                     rtol=1e-12,
                                     atol=1e-12)

    # Outer-loop (meta) optimizer
    # NOTE: Defining the meta-optimizer makes everything easier
    # because we intend to use first-order optimiser for the outer loop
    meta_opt = optax.adam(cfg.outer_lr)

    # Create the prediction model
    model = create_simple_mlp_model()

    # Partition the model - parameters  + state
    params, state = eqx.partition(model, eqx.is_inexact_array)

    def apply_model(params, state, X):
        model = eqx.combine(params, state)
        return jax.vmap(model)(X)

    def mse_loss_fn(X, Y, params):
        pred = apply_model(params, state, X)
        return jnp.square(Y - pred).mean()

    def inner_loss_fn(params, args):
        outer_params, sample = args
        # Evaluate the MSE loss on a sample input
        X, Y = sample
        pred = apply_model(params, state, X)
        mse = mse_loss_fn(X, Y, params)
        # Regularizing term
        diff = tree_add_scalar_mul(outer_params, -1, params)
        reg = (regularization_strength / 2) * tree_l2_norm(diff)

        return mse + reg

    def outer_loss_fn(params, args):
        sample = args
        # Outer loss function returns the mse without regularization
        X, Y = sample
        pred = apply_model(params, state, X)
        mse = mse_loss_fn(X, Y, params)
        return mse

    def single_task_rollout(meta_params, sample, inner_steps):
        # Recursive checkpoint adjoint - works for now
        sol = optx.minimise(
            inner_loss_fn,
            inner_opt,
            y0=meta_params,
            args=(jax.lax.stop_gradient(meta_params), sample),
            max_steps=inner_steps,
            adjoint=optx.RecursiveCheckpointAdjoint(),
            throw=False,
        )

        # Return the adapted params
        return sol.value
    
    def val_task_rollout(meta_params, sample):
        # The only difference is in the loss function - here we use the outer loss
        sol = optx.minimise(
            outer_loss_fn,
            inner_opt,
            y0=meta_params,
            args=sample,
            max_steps=inner_steps_val,
            adjoint=optx.RecursiveCheckpointAdjoint(),
            throw=False,
        )

        # Return the adapted params
        return sol.value


    def single_task_loss_and_grad(meta_params, train_sample, test_sample):
        def task_rollout_and_eval(meta_params):
            adapted_params = single_task_rollout(meta_params, train_sample,
                                                 inner_steps)
            outer_loss = outer_loss_fn(adapted_params, test_sample)
            return outer_loss

        meta_loss, meta_grad = jax.value_and_grad(task_rollout_and_eval)(
            meta_params)

        return meta_loss, meta_grad

    def multi_task_loss_and_grad(meta_params, batch):
        train_batch, test_batch = batch
        meta_losses, meta_grads = jax.vmap(single_task_loss_and_grad,
                                           in_axes=(None, 0, 0))(meta_params,
                                                                 train_batch,
                                                                 test_batch)

        # Average the meta-losses and gradients across the batch
        meta_loss = tree_mean(meta_losses, axis=0)
        meta_grad = tree_mean(meta_grads, axis=0)

        return meta_loss, meta_grad

    @jax.jit
    def maml_outer_step_fn(carry, _):
        # Written to be compatible with jax.lax.scan
        meta_params, meta_opt_state, key = carry
        # Split the key
        key, _ = jr.split(key, 2)
        # Generate a batch of tasks
        train_batch, test_batch = generate_sin_tasks(batch_size,
                                                     n_points,
                                                     key=key)
        # Get current meta loss and gradients
        meta_loss, meta_grad = multi_task_loss_and_grad(
            meta_params, (train_batch, test_batch))

        # Calculate the update
        updates, meta_opt_state = meta_opt.update(meta_grad, meta_opt_state)
        # Apply the update
        meta_params = eqx.apply_updates(meta_params, updates)

        # Return the updated meta-parameters and key, and corresponding losses
        return (meta_params, meta_opt_state, key), meta_loss

    def reptile_outer_step_fn(carry, _):
        # Written to be compatible with jax.lax.scan
        meta_params, meta_opt_state, key = carry
        # Split the key
        key, _ = jr.split(key, 2)
        # Generate a batch of tasks
        train_batch, test_batch = generate_sin_tasks(batch_size,
                                                     n_points,
                                                     key=key)
        # Rollout the tasks to obtain the adapted parameters

        adapted_params = jax.vmap(single_task_rollout,
                                  in_axes=(None, 0, None))(meta_params,
                                                           train_batch,
                                                           inner_steps)

        meta_losses = jax.vmap(outer_loss_fn, in_axes=(0, 0))(adapted_params,
                                                              test_batch)

        meta_loss = tree_mean(meta_losses, axis=0)

        adapted_params = tree_mean(adapted_params, axis=0)

        # Here, diff approximates the gradient of the meta-loss
        meta_diff = tree_add_scalar_mul(meta_params, -1, adapted_params)

        # Calculate the update
        updates, meta_opt_state = meta_opt.update(meta_diff, meta_opt_state)

        # Apply the update
        meta_params = eqx.apply_updates(meta_params, updates)

        return (meta_params, meta_opt_state, key), meta_loss

    def update_fn_from_algo_name(algo_name: str):
        available_algos = {
            "MAML": maml_outer_step_fn,
            "Reptile": reptile_outer_step_fn
        }

        if algo_name in available_algos:
            return available_algos[algo_name]
        else:
            raise NotImplementedError(
                f"Algorithm {algo_name} not implemented."
                f" Available algorithms: {available_algos.keys()}")

    ###########################################################################
    # Training loop
    ###########################################################################
    # Initialize the random key
    key = jr.PRNGKey(2)

    # Initialize the optimizer state
    meta_opt_state = meta_opt.init(params)

    # Each outer batch should have its own key - how can we ensure this?
    logger.info(f"Starting the {algo_name} training loop with {outer_steps} outer "
                f"and {inner_steps} inner steps.")

    t0 = time.time()

    update_fn = update_fn_from_algo_name(cfg.algo_name)

    (meta_params, meta_opt_state,
     key), meta_losses = jax.lax.scan(update_fn,
                                      init=(params, meta_opt_state, key),
                                      xs=None,
                                      length=outer_steps)
    t1 = time.time()
    logger.info(f"Finished in {t1 - t0:.2f}s.")

    ###########################################################################
    # Fitting a random example
    ###########################################################################
    # Note - for out of distribution tasks, we can use the exponentials
    data, labels, amp, phase = generate_sinusoids(batch_size_val,
                                                  n_points_val,
                                                  key=key)
    val_batch = (data, labels)

    adapted_meta_params = jax.vmap(val_task_rollout,
                                   in_axes=(None, 0))(meta_params,
                                                            val_batch)

    adapted_init_params = jax.vmap(val_task_rollout,
                                   in_axes=(None, 0))(params, val_batch)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)

    Ys = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_meta_params,
                                                        state, X)

    Ys0 = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_init_params,
                                                         state, X)

    # Calculate the average loss on regression task

    # The overall performance should be judged by the performance on the

    avg_loss_meta = jax.vmap(outer_loss_fn,
                             in_axes=(0, 0))(adapted_meta_params,
                                             val_batch).mean()
    avg_loss_std = jax.vmap(outer_loss_fn, in_axes=(0, 0))(adapted_init_params,
                                                           val_batch).mean()

    logger.info(f"Average performance on the regression task (validation set):"
                f" {algo_name}: {avg_loss_meta:.5f},"
                f" Standard: {avg_loss_std:.5f}")

    # Visualize the results
    n_plots = 2

    plot_sinusoid_validation(
        X,
        Ys,
        Ys0,
        amp,
        phase,
        data,
        labels,
        inner_steps,
        inner_steps_val,
        n_plots=3,
        algo_name=algo_name,
    )

    plot_meta_losses(meta_losses)


if __name__ == "__main__":
    main()
