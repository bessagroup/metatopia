"""
Example of MAML training with Optimistix on a simple sinusoidal regression task
from the original paper.
"""

# Modules
# =============================================================================
import equinox as eqx
import optimistix as optx
import lineax as lx
import optax
import jax.random as jr
import jax.numpy as jnp
import jax


from functools import partial
import time
from typing import Optional, Tuple
import numpy as np
import optimistix as optmx

import matplotlib.pyplot as plt

# Local imports
from metatopia import (
    generate_sinusoids,
    generate_sin_tasks,
    create_simple_mlp_model,
)

from typing import NamedTuple

# Authorship and Credits
# =============================================================================
__author__ = 'Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)'
__credits__ = ['Igor Kuszczak']
__status__ = 'WIP'
# =============================================================================
#

# Configuration - ensure double precision and NaN debugging
jax.config.update("jax_debug_nans", True)
jax.config.update("jax_enable_x64", True)

class MAMLConfig(NamedTuple):
    inner_lr: float
    outer_lr: float
    inner_steps: int
    outer_steps: int
    batch_size: int
    n_points: int


def default_cfg():
    return MAMLConfig(inner_lr=1e-2,
                      outer_lr=1e-3,
                      inner_steps=2,
                      outer_steps=4_000,
                      batch_size=10,
                      n_points=10)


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
        sol = optx.minimise(inner_loss_fn,
                    inner_opt,
                    y0=init_params,
                    args=sample,
                    adjoint=optx.RecursiveCheckpointAdjoint(),
                    tags = lx.positive_semidefinite_tag,
                    max_steps=inner_steps,
                    throw=False)

        # Extract and return the final params
        fin_params = sol.value
        return fin_params

    @jax.jit
    def single_task_loss(init_params, train_sample, test_sample):
        def task_rollout_and_eval(init_params):
            fin_params = single_task_rollout(init_params, train_sample)
            outer_loss = outer_loss_fn(fin_params, test_sample)
            return outer_loss

        meta_loss = task_rollout_and_eval(init_params)
        return meta_loss

    @jax.jit
    def multi_task_loss(init_params, batch):
        train_batch, test_batch = batch

        meta_losses = jax.vmap(single_task_loss,
                               in_axes=(None, 0, 0))(init_params, train_batch,
                                                     test_batch)
        # Average the meta-loss across the batch
        meta_loss = jax.tree_util.tree_map(lambda g: g.mean(axis=0),
                                           meta_losses)

        # Return meta-loss twice - the copy is read as aux output
        return meta_loss, meta_loss

    ###########################################################################
    # Training loop
    ###########################################################################
    key = jr.PRNGKey(2)

    data, labels, amp, phase = generate_sinusoids(batch_size,
                                                  n_points,
                                                  key=key)

    batch = (data, labels)

    # Initial parameters of the model become the meta parameters
    meta_params = params

    meta_losses = []
    # Each outer batch should have its own key - how can we ensure this?
    for i in range(outer_steps):
        key, subkey = jr.split(key, 2)

        train_batch, test_batch = generate_sin_tasks(batch_size,
                                                     n_points,
                                                     key=key)

        # Single descent step
        sol = optx.minimise(multi_task_loss,
                            solver=meta_opt,
                            y0=meta_params,
                            args=(train_batch, test_batch),
                            max_steps=1,
                            has_aux=True,
                            throw=False)

        meta_loss = sol.aux
        meta_losses.append(meta_loss)

        print(f"Step: {i}\tMeta-loss: {meta_loss:.4f}")

        # Update the meta_params
        meta_params = sol.value

    # Final loss and params
    meta_loss = sol.aux
    meta_params = sol.value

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

    fig, ax = plt.subplots(Ys.shape[0], 1, figsize=(8, 6))

    tanhs = lambda x, amp, phase: amp * np.tanh(x + phase)
    sines = lambda x, amp, phase: amp * np.sin(x + phase)

    for id, (Y, Y0) in enumerate(zip(Ys, Ys0)):
        ax[id].set_title(f"Task {id + 1}", fontsize=12)
        ax[id].plot(X, Y, color='r', label="MAML", linewidth=2)
        ax[id].plot(X, Y0, color='b', label=f"Standard", linewidth=2)
        ax[id].plot(X,
                    sines(X, amp[id], phase[id]),
                    linestyle='--',
                    color='k',
                    label="Ground Truth",
                    linewidth=1)
        ax[id].scatter(data[id],
                       labels[id],
                       color='k',
                       s=50,
                       label="Observations",
                       zorder=3)
        ax[id].legend(framealpha=0.5, fontsize=8)

    fig.suptitle(
        f"Model fit - MAML vs. standard initialisation ($m=${inner_steps}, $m'=${inner_steps_val})",
        fontweight='bold')
    plt.tight_layout()
    plt.show()

    plt.plot(meta_losses, label="Meta-losses")
    plt.title("Evolution of meta-losses")
    plt.show()


if __name__ == "__main__":
    main()
