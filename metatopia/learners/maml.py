import equinox as eqx
import jax.random as jr
import jax.tree_util as jtu
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner
from metatopia.utils import verbose_print, tree_l2_norm


class MAMLState(eqx.Module):
    meta_params: PyTree
    meta_opt_state: PyTree
    n_steps: int


class MAML(AbstractMetaLearner):

    def init_state(self, key):
        return MAMLState(meta_params=self.params,
                         meta_opt_state=self.meta_opt.init(self.params),
                         n_steps=0)

    def get_update_fn(self):

        def update_fn(carry, _):
            state, key = carry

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
