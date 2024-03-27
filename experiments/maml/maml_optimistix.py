"""
This file is almost identical to maml_sine.py, but uses the optimistix library
to perform the optimization. The goal of this modification is to enable
implicit differentiation throught the solver. 
"""

import equinox as eqx
import optimistix as optx
import lineax as lx
import optax
import jax.random as jr
import jax.numpy as jnp
import jax

from functools import partial
import time
import optimistix as optmx

from plot_utils import plot_sinusoid_validation, plot_meta_losses

# NOTE: Debugging nans makes the code run 3 times slower! Use sparingly!
# config.update("jax_debug_nans", True)
jax.config.update("jax_enable_x64", True)

# Local imports
from metatopia import (generate_sinusoids, generate_sin_tasks,
                       create_simple_mlp_model, logger)

from typing import NamedTuple


class MAMLConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    outer_steps: int
    batch_size: int
    n_points: int


def default_cfg():
    return MAMLConfig(
        inner_lr=1e-2,
        outer_lr=1e-3,
        inner_steps=2,
        outer_steps=4_000,
        batch_size=10,
        n_points=10,
    )


def main(cfg: MAMLConfig = default_cfg()):
    # Unpack the configuration parameters
    inner_steps = cfg.inner_steps
    outer_steps = cfg.outer_steps
    batch_size = cfg.batch_size
    n_points = cfg.n_points

    # Define the inner and outer (meta) optimizers
    # NOTE: Don't set the init to default adam, it doesn't work because
    # of a default setting in optax (eps_root=0.0)!!

    # Inner-loop optimizer
    inner_opt = optmx.OptaxMinimiser(optax.adam(cfg.inner_lr, eps_root=1e-8),
                                     rtol=1e-8,
                                     atol=1e-8)

    # Outer-loop (meta) optimizer
    meta_opt = optmx.OptaxMinimiser(optax.adam(cfg.outer_lr),
                                    rtol=1e-8,
                                    atol=1e-8)

    # Create the prediction model
    model = create_simple_mlp_model()

    # Partition the model - parameters  + state
    params, state = eqx.partition(model, eqx.is_inexact_array)

    def apply_model(params, state, X):
        model = eqx.combine(params, state)
        return jax.vmap(model)(X)

    def inner_loss_fn(params, sample):
        # Evaluate the MSE loss on a sample input
        X, Y = sample
        pred = apply_model(params, state, X)
        return jnp.square(Y - pred).mean()

    # For this example, the outer loss function is the same as the inner loss
    outer_loss_fn = inner_loss_fn

    def single_task_rollout(init_params, sample, inner_steps=inner_steps):
        # NOTE: Currently, we roll out the inner loop when differentiating
        # through the solver.

        # # Implicit adjoint
        # sol = optx.minimise(inner_loss_fn,
        #                     inner_opt,
        #                     y0=init_params,
        #                     args=sample,
        #                     adjoint=optx.ImplicitAdjoint(linear_solver=lx.CG(rtol=1e-8,
        #                                                                      atol=1e-8,
        #                                                                      max_steps=20)),
        #                     tags = lx.positive_semidefinite_tag,
        #                     max_steps=inner_steps,
        #                     throw=False)

        # Recursive adjoint
        sol = optx.minimise(
            inner_loss_fn,
            inner_opt,
            y0=init_params,
            args=sample,
            adjoint=optx.RecursiveCheckpointAdjoint(),
            tags=lx.positive_semidefinite_tag,
            max_steps=inner_steps,
            throw=False,
        )

        # Extract and return the final params
        fin_params = sol.value
        return fin_params

    def single_task_loss(init_params, train_sample, test_sample):

        def task_rollout_and_eval(init_params):
            fin_params = single_task_rollout(init_params, train_sample)
            outer_loss = outer_loss_fn(fin_params, test_sample)
            return outer_loss

        meta_loss = task_rollout_and_eval(init_params)
        return meta_loss

    def multi_task_loss(init_params, batch):
        train_batch, test_batch = batch
        meta_losses = jax.vmap(single_task_loss,
                               in_axes=(None, 0, 0))(init_params, train_batch,
                                                     test_batch)
        # Average the meta-loss across the batch
        meta_loss = jax.tree_util.tree_map(lambda g: g.mean(axis=0),
                                           meta_losses)

        return meta_loss, meta_loss

    @jax.jit
    def outer_step_scan_fn(carry, _):
        # Written to be compatible with jax.lax.scan
        meta_params, key = carry
        # Split the key
        key, _ = jr.split(key, 2)
        # Generate a batch of tasks
        train_batch, test_batch = generate_sin_tasks(batch_size,
                                                     n_points,
                                                     key=key)
        # Single descent step
        sol = optx.minimise(
            multi_task_loss,
            solver=meta_opt,
            y0=meta_params,
            args=(train_batch, test_batch),
            max_steps=1,
            has_aux=True,
            throw=False,
        )

        # Return the updated meta-parameters and key, and corresponding losses        
        return (sol.value, key),sol.aux

    ###########################################################################
    # Training loop
    ###########################################################################
    # IInitialize the random key
    key = jr.PRNGKey(2)

    # Each outer batch should have its own key - how can we ensure this?
    logger.info(f"Starting a meta-training loop with {outer_steps} steps.")
    t0 = time.time()
    (meta_params, key), meta_losses = jax.lax.scan(outer_step_scan_fn,
                                                   init=(params, key),
                                                   xs=None,
                                                   length=outer_steps)
    t1 = time.time()
    logger.info(f"Finished in {t1 - t0:.2f}s")

    ###########################################################################
    # Fitting a random example
    ###########################################################################

    # Now let's fit a random problem with init and meta params for comparison
    val_batch_size = 2
    # Note - for out of distribution tasks, we can use the exponentials
    data, labels, amp, phase = generate_sinusoids(val_batch_size,
                                                  n_points,
                                                  key=key)
    val_batch = (data, labels)

    inner_steps_val = 10  # More steps, causse we are doing out of distribution
    val_task_rollout = partial(single_task_rollout,
                               inner_steps=inner_steps_val)

    adapted_meta_params = jax.vmap(val_task_rollout,
                                   in_axes=(None, 0))(meta_params, val_batch)

    adapted_init_params = jax.vmap(val_task_rollout,
                                   in_axes=(None, 0))(params, val_batch)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)
    Ys = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_meta_params,
                                                        state, X)
    Ys0 = jax.vmap(apply_model, in_axes=(0, None, None))(adapted_init_params,
                                                         state, X)

    # Visualize the results
    plot_sinusoid_validation(X, Ys, Ys0, amp, phase, data, labels, inner_steps,
                             inner_steps_val)
    plot_meta_losses(meta_losses)


if __name__ == "__main__":
    main()
