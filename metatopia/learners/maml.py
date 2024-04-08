import equinox as eqx
import jax.random as jr
from .base import AbstractMetaLearner

class MAML(AbstractMetaLearner):
    def get_update_fn(self):
        def update_fn(carry, _):
            # Written to be compatible with jax.lax.scan
            meta_params, meta_opt_state, key = carry
            # Split the key
            key, _ = jr.split(key, 2)

            # Generate a batch of tasks
            train_batch, test_batch = self.task_generator(key=key)

            # Get current meta loss and gradients
            meta_loss, meta_grad = self.multi_task_loss_and_grad(
                meta_params, (train_batch, test_batch))

            # Calculate the update
            updates, meta_opt_state = self.meta_opt.update(
                meta_grad, meta_opt_state)

            # Apply the update
            meta_params = eqx.apply_updates(meta_params, updates)

            # Return the updated meta-parameters and key, and corresponding losses
            return (meta_params, meta_opt_state, key), meta_loss

        return update_fn
