import equinox as eqx
import jax.random as jr
import jax.tree_util as jtu
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner, AbstractMetaLearnerState
from metatopia.utils import verbose_print, tree_l2_norm, tree_mean


class MAMLState(AbstractMetaLearnerState):
    meta_params: PyTree
    meta_opt_state: PyTree
    n_steps: int


class MAML(AbstractMetaLearner):

    def initialise_learner_state(self, key):
        meta_params = self.params
        return MAMLState(meta_params=meta_params,
                         meta_opt_state=self.meta_opt.init(meta_params),
                         n_steps=0)

    def single_task_loss_and_grad(self, params, train_sample, test_sample,
                                  inner_steps):
        """
        Adapt the meta-learner to a single task and evaluate the loss and gradient
        on a test sample. This is used in MAML-like algorithms.
        """

        test_sample = self.preprocess_sample_fn(test_sample)
        train_sample = self.preprocess_sample_fn(train_sample)

        def task_rollout_and_eval(params):
            adapted_params, inner_losses, logs = self.adapt_single_task(
                params, train_sample, inner_steps)

            meta_loss, _ = self.outer_loss_fn(adapted_params, self.static,
                                              test_sample)

            return meta_loss, logs

        (meta_loss,
         logs), meta_grad = jax.value_and_grad(task_rollout_and_eval,
                                               has_aux=True)(params)

        return meta_loss, meta_grad, logs

    def multi_task_loss_and_grad(self, params, batch, inner_steps):
        """
        Evaluates the meta-learner loss and gradient on a batch of tasks.
        """
        train_batch, test_batch = batch
        meta_losses, meta_grads, metrics = eqx.filter_vmap(
            self.single_task_loss_and_grad,
            in_axes=(None, 0, 0, None))(params, train_batch, test_batch,
                                        inner_steps)

        meta_loss = tree_mean(meta_losses, axis=0)
        meta_grad = tree_mean(meta_grads, axis=0)

        # # Calculate the L2 norm of the gradient for debugging
        # meta_grad_norm = tree_l2_norm(meta_grad)

        # jax.debug.print("Meta grad L2 norm: {x}", x=meta_grad_norm)

        return meta_loss, meta_grad, metrics

    def get_update_fn(self):

        def update_fn(carry, _):
            state, key = carry
            # Split the key
            key, subkey = jr.split(key, 2)

            # Generate a batch of tasks - for now they are the same
            train_batch, test_batch = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=subkey)

            # Get current meta loss and gradients
            meta_loss, meta_grad, metrics = self.multi_task_loss_and_grad(
                state.meta_params, (train_batch, test_batch),
                self.learner_cfg.inner_steps)

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, state.meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(state.meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(state.n_steps, meta_loss,
                              self.learner_cfg.outer_steps, self.log_every_n)

            updated_state = MAMLState(meta_params=meta_params,
                                      meta_opt_state=meta_opt_state,
                                      n_steps=state.n_steps + 1)

            # Return the updated meta-parameters and key, and corresponding losses
            return (updated_state, key), (meta_loss, metrics)

        return update_fn
