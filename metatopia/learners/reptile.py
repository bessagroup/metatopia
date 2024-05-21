import equinox as eqx
from jaxtyping import PyTree
import jax.random as jr
import jax
from .base_learner import AbstractMetaLearner, AbstractMetaLearnerState
from metatopia.utils import (tree_mean, tree_std, tree_add_scalar_mul,
                             verbose_print, tree_l2_norm, tree_div)
import jax.tree_util as jtu


class ReptileState(AbstractMetaLearnerState):
    """
    State of the Reptile meta-learner.
    """
    meta_params: PyTree
    meta_opt_state: PyTree
    n_steps: int


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    def initialise_learner_state(self, key):
        meta_params = self.params
        return ReptileState(meta_params=meta_params,
                            meta_opt_state=self.meta_opt.init(meta_params),
                            n_steps=0)

    def meta_grad(self, adapted_params, meta_params):
        avg_adapted_params = tree_mean(adapted_params, axis=0)
        meta_grad = tree_add_scalar_mul(meta_params, -1.0, avg_adapted_params)

        # Scale the gradient
        factor = self.learner_cfg.inner_lr * self.learner_cfg.inner_steps
        return jtu.tree_map(lambda x: x / factor, meta_grad)

    def get_update_fn(self):

        def update_fn(carry, _):
            state, key = carry

            key, subkey = jr.split(key, 2)

            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=subkey)

            adapted_params, inner_losses, logs = self.adapt(
                state.meta_params, train_batch, self.learner_cfg.inner_steps)

            meta_losses = self.batched_meta_loss(adapted_params, train_batch)
            meta_loss = tree_mean(meta_losses, axis=0)

            meta_grad = self.meta_grad(adapted_params, state.meta_params)
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, state.meta_opt_state)

            meta_params = eqx.apply_updates(state.meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            updated_state = ReptileState(meta_params=meta_params,
                                         meta_opt_state=meta_opt_state,
                                         n_steps=state.n_steps + 1)

            return (updated_state, key), (meta_loss, logs)

        return update_fn


class VRReptileState(AbstractMetaLearnerState):
    meta_params: PyTree  # w_t
    prev_meta_params: PyTree  # w_t-1
    prev_meta_grad: PyTree  # c_t-1
    meta_opt_state: PyTree
    n_steps: int


class VRReptile(Reptile):
    """
    Variance-reduced Reptile variant based on the STORM algorithm.
    https://proceedings.mlr.press/v162/yang22g/yang22g.pdf
    """

    def initialise_learner_state(self, key):
        init_meta_params = self.params  # w0
        meta_opt_state = self.meta_opt.init(init_meta_params)

        # Standard Reptile step - Algorithm 3, Lines 2-12
        train_batch, _ = self.task_generator_fn(
            batch_size=self.learner_cfg.batch_size, key=key)

        adapted_params, inner_losses, logs = self.adapt(
            init_meta_params, train_batch, self.learner_cfg.inner_steps)

        meta_losses = self.batched_meta_loss(adapted_params, train_batch)
        meta_loss = tree_mean(meta_losses, axis=0)

        meta_grad = self.meta_grad(adapted_params, init_meta_params)

        # Calculate the update
        updates, meta_opt_state = self.meta_opt.update(meta_grad,
                                                       meta_opt_state)

        # Apply the update
        meta_params = eqx.apply_updates(init_meta_params, updates)

        return VRReptileState(
            prev_meta_params=init_meta_params,
            meta_params=meta_params,
            prev_meta_grad=meta_grad,  # c_0
            meta_opt_state=meta_opt_state,
            n_steps=0)

    def get_update_fn(self):

        def update_fn(carry, _):

            state, key = carry
            # Split the key to avoid reuse
            key, subkey = jr.split(key, 2)

            # Sample a batch of task from the distribution
            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=subkey)

            adapted_params, loss_history, logs = self.adapt(
                state.meta_params, train_batch, self.learner_cfg.inner_steps)

            meta_losses = self.batched_meta_loss(adapted_params, train_batch)
            meta_loss = tree_mean(meta_losses, axis=0)
            meta_grad = self.meta_grad(adapted_params, state.meta_params)

            # NOTE: fpmp - from previous meta param

            adapted_fpmp, loss_history_fpmp, logs_fpmp = self.adapt(
                state.prev_meta_params, train_batch,
                self.learner_cfg.inner_steps)

            # Here, diff approximates the gradient of the meta-loss
            meta_grad_fpmp = self.meta_grad(adapted_fpmp,
                                            state.prev_meta_params)

            diff = tree_add_scalar_mul(state.prev_meta_grad, -1.0,
                                       meta_grad_fpmp)  # c_t-1 - d_t-1

            # NOTE: gamma should be a hyperparameter!
            gamma = 0.1
            vr_meta_grad = tree_add_scalar_mul(meta_grad, (1 - gamma), diff)

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                vr_meta_grad, state.meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(state.meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            updated_state = VRReptileState(prev_meta_params=state.meta_params,
                                           meta_params=meta_params,
                                           prev_meta_grad=vr_meta_grad,
                                           meta_opt_state=meta_opt_state,
                                           n_steps=state.n_steps + 1)

            return (updated_state, key), (meta_loss, logs)

        return update_fn
