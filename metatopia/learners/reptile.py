import equinox as eqx
from jaxtyping import PyTree
import jax.random as jr
import jax.numpy as jnp
import jax
from .base_learner import AbstractMetaLearner, AbstractMetaLearnerState
from metatopia.utils import (tree_mean, tree_add_scalar_mul, verbose_print,
                             tree_l2_norm)
import jax.tree_util as jtu


class ReptileState(AbstractMetaLearnerState):
    """
    State of the Reptile meta-learner.
    """
    params: PyTree
    static: PyTree
    opt_state: PyTree
    n_steps: int


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    def initialise_learner_state(self, key):
        params, static = eqx.partition(self.model, eqx.is_array)

        return ReptileState(params=params,
                            static=static,
                            opt_state=self.meta_opt.init(params),
                            n_steps=jnp.array(0))

    def meta_grad(self, adapted_params, meta_params):
        avg_adapted_params = tree_mean(adapted_params, axis=0)
        meta_grad = tree_add_scalar_mul(meta_params, -1.0, avg_adapted_params)

        # Scale the gradient
        factor = self.learner_cfg.inner_lr * self.learner_cfg.inner_steps
        return jtu.tree_map(lambda x: x / factor, meta_grad)

    def get_update_fn(self, static_state):

        def update_fn(carry, _):
            dynamic_state, key = carry
            meta_state = eqx.combine(static_state, dynamic_state)

            key, subkey = jr.split(key, 2)

            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=subkey)

            adapted_params, inner_losses, logs = self.adapt(
                meta_state.params, meta_state.static, train_batch,
                self.learner_cfg.inner_steps)

            meta_losses = self.evaluate(adapted_params, meta_state.static,
                                        train_batch)
            meta_loss = tree_mean(meta_losses, axis=0)

            meta_grad = self.meta_grad(adapted_params, meta_state.params)

            updates, opt_state = self.meta_opt.update(meta_grad,
                                                      meta_state.opt_state)

            params = eqx.apply_updates(meta_state.params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(meta_state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            new_state = ReptileState(params=params,
                                     static=meta_state.static,
                                     opt_state=opt_state,
                                     n_steps=meta_state.n_steps + 1)

            new_dynamic_state, new_static_state = eqx.partition(
                new_state, eqx.is_array)

            # jax.debug.print('new_static_state {x}', x=new_static_state)
            # jax.debug.print('static_state {x}', x=static_state)

            assert eqx.tree_equal(static_state, new_static_state) is True

            return (new_dynamic_state, key), (meta_loss, logs)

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

        meta_losses = self.evaluate(adapted_params, train_batch)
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

            meta_losses = self.evaluate(adapted_params, train_batch)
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
