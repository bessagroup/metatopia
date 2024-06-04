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
    n_steps: jax.Array


class Reptile(AbstractMetaLearner):
    """
    https://arxiv.org/pdf/1803.02999.pdf
    """

    def initialise_learner_state(self, *, key):
        params, static = eqx.partition(self.model, eqx.is_array)

        return ReptileState(params=params,
                            static=static,
                            opt_state=self.meta_opt.init(params),
                            n_steps=jnp.array(0))

    def meta_grad(self, adapted_params, meta_params, inner_lr, inner_steps):
        avg_adapted_params = tree_mean(adapted_params, axis=0)
        meta_grad = tree_add_scalar_mul(meta_params, -1.0, avg_adapted_params)
        return jtu.tree_map(lambda x: x / (inner_lr * inner_steps), meta_grad)

    def get_update_fn(self, static_state, learner_cfg, task_generator_fn):
        def update_fn(carry, _):
            dynamic_state, key = carry
            meta_state = eqx.combine(static_state, dynamic_state)

            key, subkey = jr.split(key, 2)

            train_batch, _ = task_generator_fn(
                batch_size=learner_cfg.batch_size, key=subkey)

            adapted_params, inner_losses, metrics = self.adapt(
                meta_state.params, meta_state.static, train_batch,
                learner_cfg.inner_steps)

            meta_losses = self.evaluate(adapted_params, meta_state.static,
                                        train_batch)
            meta_loss = tree_mean(meta_losses, axis=0)

            meta_grad = self.meta_grad(adapted_params, meta_state.params,
                                       learner_cfg.inner_lr,
                                       learner_cfg.inner_steps)

            updates, opt_state = self.meta_opt.update(meta_grad,
                                                      meta_state.opt_state)

            params = eqx.apply_updates(meta_state.params, updates)

            # Evaluates to True if log_every_n is not 0 or None
            if self.log_every_n:
                verbose_print(meta_state.n_steps, meta_loss,
                              learner_cfg.outer_steps, self.log_every_n)

            new_state = ReptileState(params=params,
                                     static=meta_state.static,
                                     opt_state=opt_state,
                                     n_steps=meta_state.n_steps + 1)

            new_dynamic_state, new_static_state = eqx.partition(
                new_state, eqx.is_array)

            assert eqx.tree_equal(static_state, new_static_state) is True

            return (new_dynamic_state, key), (meta_loss, metrics)

        return update_fn

