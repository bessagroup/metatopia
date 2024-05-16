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
        meta_params = self.init_params
        return ReptileState(meta_params=meta_params,
                            meta_opt_state=self.meta_opt.init(meta_params),
                            n_steps=0)

    def get_update_fn(self):

        def update_fn(carry, _):
            state, key = carry

            # Split the key to avoid key reuse
            key, _ = jr.split(key, 2)

            # Sample a batch of task from the distribution
            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=key)

            adapted_params, loss_history, metrics = self.adapt(
                state.meta_params, train_batch, self.learner_cfg.inner_steps)

            # Meta loss is used to track the performance of the meta-learner
            # Calculate the outer loss on the adapted params
            losses = self.multi_task_loss(adapted_params, train_batch)
            meta_loss = tree_mean(losses, axis=0)

            # Calculate the gradient of the meta-loss
            adapted_params = tree_mean(adapted_params, axis=0)

            # Here, diff approximates the gradient of the meta-loss
            meta_grad = tree_add_scalar_mul(state.meta_params, -1.0,
                                            adapted_params)

            # Divide by the learning rate and the number of inner steps
            meta_grad = jtu.tree_map(
                lambda x: x /
                (self.learner_cfg.inner_steps * self.learner_cfg.inner_lr),
                meta_grad)

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, state.meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(state.meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            updated_state = ReptileState(meta_params=meta_params,
                                         meta_opt_state=meta_opt_state,
                                         n_steps=state.n_steps + 1)

            return (updated_state, key), (meta_loss, metrics)

        return update_fn


class VRReptileState(AbstractMetaLearnerState):
    meta_params: PyTree  # w_t
    prev_meta_params: PyTree  # w_t-1
    prev_meta_grad: PyTree  # c_t-1
    meta_opt_state: PyTree
    n_steps: int


class VRReptile(AbstractMetaLearner):
    """
    Variance-reduced Reptile variant based on the STORM algorithm.
    https://proceedings.mlr.press/v162/yang22g/yang22g.pdf
    """

    def initialise_learner_state(self, key):
        init_meta_params = self.init_params  # w0
        meta_opt_state = self.meta_opt.init(init_meta_params)

        # Standard Reptile step - Algorithm 3, Lines 2-12
        train_batch, _ = self.task_generator_fn(
            batch_size=self.learner_cfg.batch_size, key=key)

        adapted_params, loss_history, metrics = self.adapt(
            init_meta_params, train_batch, self.learner_cfg.inner_steps)

        # Meta loss is used to track the performance of the meta-learner
        final_losses = loss_history[:, -1]
        meta_loss = tree_mean(final_losses, axis=0)

        adapted_params = tree_mean(adapted_params, axis=0)
        meta_grad = tree_add_scalar_mul(init_meta_params, -1.0, adapted_params)

        # c0
        meta_grad = jtu.tree_map(
            lambda x: x /
            (self.learner_cfg.inner_steps * self.learner_cfg.inner_lr),
            meta_grad)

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
            key, _ = jr.split(key, 2)

            # Sample a batch of task from the distribution
            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=key)

            adapted_params, loss_history, metrics = self.adapt(
                state.meta_params, train_batch, self.learner_cfg.inner_steps)

            final_losses = loss_history[:, -1]
            meta_loss = tree_mean(final_losses, axis=0)

            adapted_params = tree_mean(adapted_params, axis=0)

            # Here, diff approximates the gradient of the meta-loss
            meta_grad = tree_add_scalar_mul(state.meta_params, -1.0,
                                            adapted_params)

            # Divide by the learning rate and the number of inner steps
            meta_grad = jtu.tree_map(
                lambda x: x /
                (self.learner_cfg.inner_steps * self.learner_cfg.inner_lr),
                meta_grad)  # c_{t} unmodified

            # NOTE: Code repetition - get rid of this at some point

            # NOTE: Abbreviation flip - from last iteration params

            adapted_flip, loss_history_flip, _ = self.adapt(
                state.prev_meta_params, train_batch,
                self.learner_cfg.inner_steps)

            adapted_flip = tree_mean(adapted_flip, axis=0)

            # Here, diff approximates the gradient of the meta-loss
            meta_grad_flip = tree_add_scalar_mul(state.prev_meta_params, -1.0,
                                                 adapted_flip)  # d_t-1

            # Divide by the learning rate and the number of inner steps
            meta_grad_flip = jtu.tree_map(
                lambda x: x /
                (self.learner_cfg.inner_steps * self.learner_cfg.inner_lr),
                meta_grad_flip)  # d_{t-1

            diff = tree_add_scalar_mul(state.prev_meta_grad, -1.0,
                                       meta_grad_flip)  # c_t-1 - d_t-1

            # NOTE: This should be a hyperparameter
            gamma = 0.5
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

            return (updated_state, key), (meta_loss, metrics)

        return update_fn
