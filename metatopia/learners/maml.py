import equinox as eqx
import jax.random as jr
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner, AbstractMetaLearnerState
from metatopia.utils import verbose_print, tree_l2_norm, tree_mean




class MAMLState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: PyTree
    n_steps: jax.Array


class MAML(AbstractMetaLearner):

    def initialise_learner_state(self, key):
        params, static = eqx.partition(self.model, eqx.is_array)
        return MAMLState(params=params,
                         static=static,
                         opt_state=self.meta_opt.init(params),
                         n_steps=jnp.array(0))

    def single_task_loss_and_grad(self, params, static, sample, inner_steps):
        """
        Adapt the meta-learner to a single task and evaluate the loss and gradient
        on a test sample. This is used in MAML-like algorithms.
        """
        # Unpack the samples
        test_sample, train_sample = sample

        test_sample = self.preprocess_sample_fn(test_sample)
        train_sample = self.preprocess_sample_fn(train_sample)

        def task_rollout_and_eval(params):
            adapted_params, inner_losses, logs = self.adapt_single_task(
                params, static, train_sample, inner_steps)

            meta_loss = self.evaluate_single_task(adapted_params, static,
                                                  test_sample)

            return meta_loss, logs

        (meta_loss,
         logs), meta_grad = jax.value_and_grad(task_rollout_and_eval,
                                               has_aux=True)(params)

        return meta_loss, meta_grad, logs

    def multi_task_loss_and_grad(self, params, static, batch, inner_steps):
        """
        Evaluates the meta-learner loss and gradient on a batch of tasks.
        """
        meta_losses, meta_grads, metrics = eqx.filter_vmap(
            self.single_task_loss_and_grad,
            in_axes=(None, None, 0, None))(params, static, batch, inner_steps)

        meta_loss = tree_mean(meta_losses, axis=0)
        meta_grad = tree_mean(meta_grads, axis=0)

        return meta_loss, meta_grad, metrics

    def get_update_fn(self, static_state):

        def update_fn(carry, _):
            dynamic_state, key = carry
            meta_state = eqx.combine(static_state, dynamic_state)

            # Split the key
            key, subkey = jr.split(key, 2)

            # Generate a batch of tasks
            batch = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=subkey)

            # Get current meta loss and gradients
            meta_loss, meta_grad, metrics = self.multi_task_loss_and_grad(
                meta_state.params, meta_state.static, batch,
                self.learner_cfg.inner_steps)

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, meta_state.opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(meta_state.params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(meta_state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            new_state = MAMLState(params=meta_params,
                                  static=meta_state.static,
                                  opt_state=meta_opt_state,
                                  n_steps=meta_state.n_steps + 1)

            new_dynamic_state, new_static_state = eqx.partition(
                new_state, eqx.is_array)

            assert eqx.tree_equal(static_state, new_static_state) is True

            # Return the updated meta-parameters and key, and corresponding losses
            return (new_dynamic_state, key), (meta_loss, metrics)

        return update_fn
