import equinox as eqx
import jax.random as jr
import jax.tree_util as jtu
import jax
from .base_learner import AbstractMetaLearner
from metatopia.utils import verbose_print, tree_l2_norm


class MAML(AbstractMetaLearner):

    def get_update_fn(self):

        def update_fn(carry, _):
            n_steps, meta_params, meta_opt_state, key = carry

            # Split the key
            key, _ = jr.split(key, 2)

            # Generate a batch of tasks - for now they are the same
            train_batch, test_batch = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=key)
            # test_batch = self.task_generator_fn(key=key)

            # [NOTE] - it's not quite correct now! In TopOpt tasks, we
            # are not optimising for generalisation now

            # Get current meta loss and gradients
            meta_loss, meta_grad, metrics = self.multi_task_loss_and_grad(
                meta_params, (train_batch, test_batch),
                self.learner_cfg.inner_steps)
            
            jax.debug.print("Meta-grad norm {x}", x=tree_l2_norm(meta_grad))

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(n_steps, meta_loss, self.learner_cfg.outer_steps,
                              self.log_every_n)

            # Return the updated meta-parameters and key, and corresponding losses
            return (n_steps + 1, meta_params, meta_opt_state, key), (meta_loss,
                                                                     metrics)

        return update_fn
