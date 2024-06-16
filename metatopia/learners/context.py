from typing import Any, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

import metatopia as mtp

from .base_learner import (
    AbstractContextMetaLearner,
    AbstractMetaLearner,
    AbstractMetaLearnerState,
)


class ContextMetaLearnerState(AbstractMetaLearnerState):
    params: PyTree
    static: PyTree
    opt_state: PyTree


class ContextMetaLearner(AbstractContextMetaLearner):
    """
    This is a generic meta-learner that can be used to implement any
    meta-learning algorithm which uses different subsets of model's
    learnable parameters at adaptation and meta-update. Examples include
    ANIL, where only the final layer weights are adapted to each task,
    as well as CAVIA, which has a learnable context parameter.

    shared_filter and context_filter are PyTrees with the same structure
    as the model's parameters. The leaves of these PyTrees should be
    boolean values, where True means that the corresponding parameter is
    used in adaptation (shared_filter) or meta-update (context_filter).

    """

    base_learner: AbstractMetaLearner
    shared_filter: PyTree
    context_filter: PyTree
    name: str = "ContextML"

    def __post_init__(self):
        if self.base_learner.name == "Reptile":
            mtp.logger.warning(
                "Reptile's update rule is incompatible with ContextML. "
                "Use a MAML-like base learner to ensure efficient learning."
            )

    def init_state(self):
        """
        Returns the initial state for the meta-learner.
        """
        params, static = eqx.partition(self.model, self.shared_filter)

        return ContextMetaLearnerState(
            params=params,
            static=static,
            opt_state=self.meta_opt.init(params),
        )

    def adapt(
        self, params: PyTree, static: PyTree, batch: Any, steps: int
    ) -> Tuple[PyTree, jax.Array, PyTree]:

        return self.base_learner.adapt(params, static, batch, steps)

    # def adapt_and_evaluate(self, params, static, batch, steps):
    #     meta_model = eqx.combine(params, static)
    #     context_params, context_static = eqx.partition(
    #         meta_model, self.context_filter
    #     )
    #     adapted_params, losses, metrics = self.base_learner.adapt_and_evaluate(
    #         context_params, context_static, batch, steps
    #     )
    #     return adapted_params, losses, metrics

    def update(
        self,
        state: ContextMetaLearnerState,
        batch: Any,
        cfg: mtp.LearnerConfig,
    ):
        """
        Returns an updated meta learner state given the meta-batch.
        """

        # [NOTE]: Only works for MAML for now
        def multi_task_loss(params, static, batch, steps):
            model = eqx.combine(params, static)
            context_params, context_static = eqx.partition(
                model, self.context_filter
            )
            # Adapt only the context parameters
            _, losses, metrics = self.adapt_and_evaluate(
                context_params, context_static, batch, steps
            )

            return jnp.mean(losses), metrics

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            multi_task_loss, has_aux=True
        )(
            state.params,
            state.static,
            batch,
            cfg.inner_steps,
        )

        updates, opt_state = self.meta_opt.update(meta_grad, state.opt_state)
        params = eqx.apply_updates(state.params, updates)

        new_state = ContextMetaLearnerState(
            params=params, static=state.static, opt_state=opt_state
        )

        return new_state, meta_loss, metrics
