import equinox as eqx
import jax.random as jr
import jax
from .base_learner import AbstractMetaLearner
from metatopia.utils import (tree_mean, tree_std, tree_add_scalar_mul,
                             verbose_print, tree_l2_norm, tree_div)
import jax.tree_util as jtu


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    def get_update_fn(self):

        def update_fn(carry, _):
            # Written to be compatible with jax.lax.scan
            n_steps, meta_params, meta_opt_state, key = carry

            # Split the key
            key, _ = jr.split(key, 2)

            # Sample a task from the distribution
            train_batch, _ = self.task_generator_fn(
                batch_size=self.learner_cfg.batch_size, key=key)

            adapted_params, losses, metrics = self.multi_task_rollout(
                meta_params, train_batch, self.learner_cfg.inner_steps)

            # Per-task loss whitening
            final_losses = jtu.tree_map(lambda x: x[:, -1], losses)
            meta_loss = tree_mean(final_losses, axis=0)
            adapted_params = tree_mean(adapted_params, axis=0)

            # Here, diff approximates the gradient of the meta-loss
            meta_grad = tree_add_scalar_mul(meta_params, -1, adapted_params)

            # jax.debug.print("Meta-grad norm {x}", x=tree_l2_norm(meta_grad))

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(meta_params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(n_steps, meta_loss, self.learner_cfg.outer_steps,
                              self.log_every_n)

            return (n_steps + 1, meta_params, meta_opt_state, key), (meta_loss,
                                                                     metrics)

        return update_fn
