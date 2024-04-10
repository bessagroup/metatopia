import equinox as eqx
import jax.random as jr
from .base import AbstractMetaLearner
from metatopia.utils import tree_mean, tree_add_scalar_mul, verbose_print


class Reptile(AbstractMetaLearner):

    def get_update_fn(self):

        def update_fn(carry, _):
            # Written to be compatible with jax.lax.scan
            n_steps, meta_params, meta_opt_state, key = carry
            # Split the key
            key, _ = jr.split(key, 2)

            # Generate a batch of tasks
            train_batch, test_batch = self.task_generator(key=key)

            # Rollout the tasks to obtain the adapted parameters
            adapted_params = self.multi_task_rollout(meta_params, train_batch)
            meta_losses = self.multi_task_loss(adapted_params, test_batch)

            meta_loss = tree_mean(meta_losses, axis=0)
            adapted_params = tree_mean(adapted_params, axis=0)

            # Here, diff approximates the gradient of the meta-loss
            meta_diff = tree_add_scalar_mul(meta_params, -1, adapted_params)
            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_diff, meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(n_steps, meta_loss, self.learner_cfg.outer_steps,
                              self.log_every_n)


            return (n_steps + 1, meta_params, meta_opt_state, key), meta_loss

        return update_fn
