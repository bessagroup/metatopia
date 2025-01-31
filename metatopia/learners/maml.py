from typing import Any, Callable, Union, Tuple, Dict

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree

from .base_learner import AbstractMetaLearner


AxisSpec = Union[bool, Callable[[Any], bool]]


class MAML(AbstractMetaLearner):
    """
    Implementation of Model-Agnostic Meta-Learning (MAML) [1], which
    learns an initialization for a base model that can be quickly
    adapted to new tasks with few gradient steps.

    Notes
    -----
    MAML's memory usage can be reduced by enabling gradient
    checkpointing (use_grad_checkpointing=True), which recomputes
    intermediate values during the backward pass instead of storing
    them. This comes at the cost of increased computation time.

    When using Adam as the inner optimizer, set eps_root=1e-8 to enable
    differentiation through the inner loop.

    The inner_filter and outer_filter parameters can be used to
    implement variants of MAML that only adapt or meta-learn specific
    parts of the model, e.g. ANIL, BOIL or CAVIA. By default, all
    learnable parameters are both adapted and meta-learned.

    References
    ----------
    [1] Finn, C., Abbeel, P., & Levine, S. (2017). Model-Agnostic
    Meta-Learning for Fast Adaptation of Deep Networks.
    https://arxiv.org/abs/1703.03400
    """

    base_model: eqx.Module
    inner_opt: optax.GradientTransformation
    outer_opt: optax.GradientTransformation
    inner_loss_fn: Callable
    outer_loss_fn: Callable
    inner_filter: PyTree[AxisSpec]
    outer_filter: PyTree[AxisSpec]

    first_order: bool = False
    use_grad_checkpointing: bool = True

    def __init__(
        self,
        base_model: eqx.Module,
        inner_opt: optax.GradientTransformation,
        outer_opt: optax.GradientTransformation,
        inner_loss_fn: Callable,
        outer_loss_fn: Callable,
        inner_filter: PyTree[AxisSpec] = eqx.is_array,
        outer_filter: PyTree[AxisSpec] = eqx.is_array,
        *,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
    ):
        """
        Initialize a MAML meta-learner.

        Parameters
        ----------
        base_model : eqx.Module
            Model used to solve the base task. Should include parameters and
            hyperparameters that will be optimized in inner and outer loops.
        inner_opt : optax.GradientTransformation
            Optimizer used for inner (task) level learning.
        outer_opt : optax.GradientTransformation
            Optimizer used for meta-optimization (outer loop).
        inner_loss_fn : Callable[[PyTree, PyTree, PyTree], Tuple[jax.Array, PyTree]]
            Loss function for task adaptation. Takes (params, static, batch) and
            returns a tuple of (scalar_loss, metrics).
        outer_loss_fn : Callable[[PyTree, PyTree, PyTree], Tuple[jax.Array, PyTree]]
            Loss function for meta-optimization. Takes (params, static, batch) and
            returns a tuple of (scalar_loss, metrics).
        inner_filter : PyTree[AxisSpec], optional
            PyTree matching the structure of base_model that determines which
            parameters are adapted in the inner loop, by default eqx.is_array.
        outer_filter : PyTree[AxisSpec], optional
            PyTree matching the structure of base_model that determines which
            parameters are updated in the outer loop, by default eqx.is_array.
        first_order : bool, optional
            If True, uses first-order approximation by ignoring second-order
            derivatives, by default False.
        use_grad_checkpointing : bool, optional
            If True, uses gradient checkpointing to reduce memory usage during
            meta-training, by default True.

        """

        self.base_model = base_model
        self.inner_opt = eqxi.closure_to_pytree(inner_opt)
        self.outer_opt = eqxi.closure_to_pytree(outer_opt)
        self.inner_loss_fn = inner_loss_fn
        self.outer_loss_fn = outer_loss_fn
        self.inner_filter = inner_filter
        self.outer_filter = outer_filter

        # MAML-specific settings
        self.first_order = first_order
        self.use_grad_checkpointing = use_grad_checkpointing

    def configure_task_with_meta_params(self,
                                        meta_params: PyTree,
                                        meta_static: PyTree
                                        ) -> Tuple[PyTree, PyTree,
                                                   optax.OptState,
                                                   Dict]:
        model = eqx.combine(meta_params, meta_static)
        task_params, task_static = eqx.partition(model, self.task_filter)
        task_opt_state = self.task_opt.init(task_params)
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               meta_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               use_ift: bool = False,
               **other_ad_kwargs):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            **other_ad_kwargs
        )
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics
