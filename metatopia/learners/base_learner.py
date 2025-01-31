"""
Main module for meta-learning.

Checks required by Igor
1. Should we vamp over teh dynamic_params when calculating the meta_loss?
2. Threading dynamic_params through the task_loss_fn and meta_loss_fn
3. Should we average the meta-losses/task-losses across the batch?
   - Currently, we are averaging the losses across the batch.
4. eqxi.scan is not reverse mode AD compatible. Should we use it?
 - Change to lax mode for forward mode AD.
 - Checkpoint mode for reverse mode AD.
"""

# Modules
# =============================================================================
from metatopia.learners.ad_utils import (_get_direct_meta_grads,
                                         _eval_vec_inv_hess_prod,
                                         _eval_vec_mixed_partial_prod)
from metatopia.utils import tree_stack
from metatopia._custom_types import (
    AxisSpec,
    InnerLosses,
    InnerMetrics,
    OuterLosses,
    OuterMetrics,
)
import metatopia as mtp
from jaxtyping import PyTree, Float
from equinox import AbstractVar
import optax
import jax.numpy as jnp
import jax
import equinox.internal as eqxi
import equinox as eqx
from typing import Any, Callable, Tuple, NamedTuple
from abc import abstractmethod

# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "Stable"


# =============================================================================

class MetaAuxData(NamedTuple):
    """Auxiliary data for meta-learning."""
    meta_metrics: Any
    task_losses: Any
    task_metrics: Any
    adapted_task_params: Any


class AbstractMetaLearner(eqx.Module, strict=True):
    """
    Abstract base class for gradient-based meta-learning algorithms.

    This class defines the interface for meta-learning algorithms that
    optimize a base model's parameters via bi-level optimization.

    Parameters
    ----------
    base_model : eqx.Module
        Model used to solve the base task. Should include parameters and
        hyperparameters that will be optimized in inner and outer
        loops.
    inner_opt : optax.GradientTransformation
        Optimizer used for inner (task) level learning.
    outer_opt : optax.GradientTransformation
        Optimizer used for outer (meta) level learning.
    inner_loss_fn : Callable[[PyTree, PyTree, PyTree], Tuple[jax.Array, PyTree]]
        Loss function used in the inner loop (adaptation). Takes
        (params, static, batch) and returns a tuple of (scalar_loss,
        metrics), where metrics is a PyTree of jax.Arrays/floats.
    outer_loss_fn : Callable[[PyTree, PyTree, PyTree], Tuple[jax.Array, PyTree]]
        Loss function used in the outer loop. Takes (params, static,
        batch) and returns a tuple of (scalar_loss, metrics), where
        metrics is a PyTree of jax.Arrays/floats.
    inner_filter : PyTree[AxisSpec]
        PyTree matching the structure of base_model. Determines which
        parameters are adapted in the inner loop.
    outer_filter : PyTree[AxisSpec]
        PyTree matching the structure of base_model. Determines which
        parameters are updated in the outer loop.
    name : str
        Identifier for the meta-learning algorithm.

    The combination of task_filter and meta_filter enables implementation
    of various meta-learning strategies:
    - MAML: adapt and meta-learn all parameters
    - ANIL: adapt only the last layer
    - CAVIA: adapt only the 'context' parameters

    Important details
    -----------------
    1. task_loss_fn signature:
        def task_loss_fn(task_params, task_static, train_batch, dynamic_params)
    2. meta_loss_fn signature:
        def meta_loss_fn(task_params, task_static, validation_batch,
                         dynamic_params, meta_params)
    """

    base_model: AbstractVar[eqx.Module]
    inner_opt: AbstractVar[optax.GradientTransformation]
    outer_opt: AbstractVar[optax.GradientTransformation]
    inner_loss_fn: AbstractVar[Callable]
    outer_loss_fn: AbstractVar[Callable]
    inner_filter: AbstractVar[PyTree[AxisSpec]]
    outer_filter: AbstractVar[PyTree[AxisSpec]]

    def adapt(
        self,
        inner_params: PyTree,
        inner_static: PyTree,
        batch: Any,
        inner_steps: int,
        inner_opt_state: optax.OptState,
        dynamic_params: dict,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
        truncated_unroll: bool = False,
        unrolled_last_steps: int = 1,
    ) -> Tuple[PyTree, PyTree, jax.Array, InnerMetrics]:
        """
        Adapt the base learner to a batch of tasks.

        Parameters
        ----------
        inner_params: PyTree
            Initial learnable parameters of the base learner that will
            be adapted during task optimization.
        inner_static: PyTree
            Static(frozen) parameters of the base learner that remain
            fixed during adaptation.
        train_batch: PyTree
            Batch of training data used for task adaptation. First
            dimension is the batch dimension.
        inner_steps: int
            Number of adaptation steps to perform for each task.
        first_order: bool, optional
            If True, uses first-order approximation by stopping
            gradients through the adaptation process, by default False.
        use_grad_checkpointing: bool, optional
            If True, uses gradient checkpointing to reduce memory usage at the cost
            of increased computation time, by default False.
        truncated_unroll : bool, optional
            If True, uses truncated backpropagation through time, by default False.
        unrolled_last_steps : int, optional
            Number of steps to unroll the last steps of the adaptation process,
            by default 1 for truncated backpropagation.

        Returns
        -------
        Tuple[PyTree, PyTree, InnerLosses, InnerMetrics]
            - Adapted task-specific parameters
            - Static parameters unchanged during adaptation
            - Array of adaptation losses
            - PyTree of metrics computed during adaptation

        Notes
        -----
        This method performs task adaptation by running on the provided
        batch of tasks. The adaptation is vectorized across the batch
        dimension for efficiency.
        """

        def _adapt(
            inner_params: PyTree,
            inner_static: PyTree,
            sample: Any,
            inner_steps: int,
            inner_opt_state: optax.OptState,
            dynamic_params: dict
        ):
            """
            Single task adaptation.

            Iterates a task-specific model through a batch of data for a fixed number
            of steps, updating the model parameters using the task_opt optimizer.
            """

            def scan_fn(carry, _):
                inner_params, opt_state, dynamic_params = carry
                (loss, metrics), grads = eqx.filter_value_and_grad(
                    self.inner_loss_fn, has_aux=True)(
                    inner_params, inner_static, sample,
                    dynamic_params)

                if first_order:
                    grads = jax.lax.stop_gradient(grads)

                updates, opt_state = self.inner_opt.update(grads,
                                                           opt_state)
                inner_params = eqx.apply_updates(inner_params, updates)
                # update the hyper-parameters
                opt_state, dynamic_params = self.task_callback(
                    opt_state, dynamic_params)
                return (inner_params, opt_state, dynamic_params), (
                    loss,
                    metrics,
                )

            (inner_params, inner_opt_state, dynamic_params), (losses, metrics) = eqxi.scan(
                scan_fn,
                (inner_params, inner_opt_state, dynamic_params),
                None,
                length=inner_steps,
                kind=("checkpoint" if use_grad_checkpointing else "lax"),
            )
            return inner_params, inner_static, losses, metrics, dynamic_params

        # Perform the adaptation by vmapping over a batch
        adapted_params, _, losses, metrics, dynamic_params = eqx.filter_vmap(
            _adapt, in_axes=(None, None, 0, None, None, None)
        )(inner_params, inner_static, batch, inner_steps, inner_opt_state,
          dynamic_params)

        # The losses here represent the losses at each step of inner loop
        return adapted_params, losses, metrics, dynamic_params

    def _meta_grad_ift(self, meta_params, meta_static,
                       train_batch, validation_batch, task_steps,
                       *, vec_invHess_fn: Callable,
                       **other_ad_kwargs: dict
                       ) -> Tuple[Tuple[Float, MetaAuxData], PyTree]:
        """Returns meta-gradient using implicit function theorem."""
        # a. Get the adapted task parameters
        (task_params, task_static, task_opt_state,
         dynamic_params) = self.configure_task_with_meta_params(
            meta_params, meta_static)
        (adapted_task_params, task_losses,
         task_metrics, dynamic_params) = self.adapt(
            task_params, task_static, train_batch, task_steps, task_opt_state,
            dynamic_params)
        # Update base model with adapted task_params
        model = eqx.combine(adapted_task_params, task_static)
        meta_params, meta_static = eqx.partition(model, self.meta_filter)
        # b. Get the direct meta gradients
        (meta_loss, meta_metrics,
         grad_meta, grad_param) = _get_direct_meta_grads(
            meta_params, adapted_task_params, task_static, validation_batch,
            dynamic_params, self.meta_loss_fn)
        # c. Get the vec - inverse Hessian product
        vec = grad_param
        vec_inv_hess_p = _eval_vec_inv_hess_prod(
            vec, vec_invHess_fn, adapted_task_params, task_static,
            train_batch, dynamic_params, self.task_loss_fn,
            **other_ad_kwargs)
        # d. Get the vec - mixed partials product
        vec = vec_inv_hess_p
        indirect_grad = _eval_vec_mixed_partial_prod(
            vec, adapted_task_params, task_static, train_batch,
            dynamic_params, self.task_loss_fn,
            self.configure_task_with_meta_params,
            self.meta_filter)
        # e. Compute the meta-gradient
        meta_grad = eqx.apply_updates(grad_meta, indirect_grad)
        aux = MetaAuxData(meta_metrics, task_losses, task_metrics,
                          adapted_task_params)
        return (meta_loss, aux), meta_grad

    def _meta_grad_unrolling(self, meta_params, meta_static,
                             train_batch, validation_batch, task_steps,
                             *, first_order: bool = False,
                             use_grad_checkpointing: bool = True,
                             truncated_unroll: bool = False,
                             unrolled_last_steps: int = 1
                             ) -> Tuple[Tuple[Float, MetaAuxData], PyTree]:
        """Returns meta-gradient using unrolling.

        Note:
        -----
        Currently, only works with reverse-mode AD.
        Average of the meta-losses across the batch is returned.
        """
        def scalar_meta_loss(meta_params):
            """Evaluates the meta-loss."""
            meta_losses, meta_aux_data = self.perform_meta_forward_pass(
                meta_params, meta_static, train_batch, validation_batch,
                task_steps, first_order, use_grad_checkpointing,
                truncated_unroll, unrolled_last_steps)
            # TODO: Igor has to check this: Should we do this?
            meta_loss = jnp.mean(meta_losses, axis=0)
            return meta_loss, meta_aux_data

        (meta_loss, aux), meta_grad = eqx.filter_value_and_grad(
            scalar_meta_loss, has_aux=True)(meta_params)
        return (meta_loss, aux), meta_grad

    def meta_grad(self, meta_params, meta_static,
                  train_batch, validation_batch, task_steps,
                  *,
                  use_ift: bool = False,
                  vec_invHess_fn: Callable = None,
                  **other_ad_kwargs: dict
                  ) -> Tuple[Tuple[Float, MetaAuxData], PyTree]:
        """Returns the meta-gradient using the specified method."""
        if use_ift:
            if vec_invHess_fn is None:
                raise ValueError(
                    "`vec_invHess_fn` must be provided when `use_ift=True`.")
            return self._meta_grad_ift(
                meta_params,
                meta_static,
                train_batch,
                validation_batch,
                task_steps,
                vec_invHess_fn=vec_invHess_fn,
                **other_ad_kwargs,
            )

        return self._meta_grad_unrolling(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            **other_ad_kwargs,
        )

    def perform_meta_forward_pass(self, meta_params: PyTree,
                                  meta_static: PyTree,
                                  train_batch, validation_batch, task_steps,
                                  first_order: bool = False,
                                  use_grad_checkpointing: bool = True,
                                  truncated_unroll: bool = False,
                                  unrolled_last_steps: int = 1
                                  ) -> Tuple[OuterLosses, MetaAuxData]:
        """Forward pass for the meta-learner.

        Parameters
        ----------
        meta_params : PyTree
            Meta-parameters of the model.
        meta_static : PyTree
            Static parameters of the base learner.
        train_batch : Any
            Training batch data.
        validation_batch : Any
            Validation batch data.
        task_steps : int
            Number of adaptation steps to perform.

        Returns
        -------
        Tuple[PyTree, PyTree, PyTree, PyTree, PyTree]
            Meta-losses, meta-metrics, task-losses, task-metrics, and adapted task parameters.
        """
        # a. Inject
        (task_params, task_static, task_opt_state,
         dynamic_params) = self.configure_task_with_meta_params(
            meta_params, meta_static)
        # b. Adapt - Run inner optimization
        (adapted_task_params, task_losses,
         task_metrics, dynamic_params) = self.adapt(
            task_params, task_static, train_batch, task_steps, task_opt_state,
            dynamic_params, first_order, use_grad_checkpointing,
            truncated_unroll, unrolled_last_steps)
        # adapted_params represent a bag of parameters, one for each task
        # c. Evaluate meta loss
        vmapped_meta_loss_fn = vectorize_meta_loss_fn(self.meta_loss_fn)
        # TODO: Igor has to check this
        meta_losses, meta_metrics = vmapped_meta_loss_fn(
            adapted_task_params, task_static, validation_batch, dynamic_params,
            meta_params)
        aux_data = MetaAuxData(meta_metrics, task_losses,
                               task_metrics, adapted_task_params)
        return meta_losses, aux_data

    @abstractmethod
    def configure_task_with_meta_params(self, meta_params: PyTree,
                                        meta_static: PyTree
                                        ) -> Tuple[PyTree, PyTree,
                                                   optax.OptState, dict]:
        """
        Configures the task optimization with meta parameters.

        Provides the link between the meta-parameters and the inner
        task optimization process. This function is used to inject
        parameters such as:
        - optimizer hyper-parameters (e.g. MetaSGD)
        - task-specific hyper-parameters (e.g. inner model initialization)

        This function is called once before each task optimization.

        Parameters
        ----------
        meta_params : PyTree
            Meta-parameters of the model.
        meta_static : PyTree
            Static parameters of the base learner.

        Returns
        -------
        Tuple[PyTree, PyTree, optax.OptState, dict]
            Task parameters, static parameters, task optimizer state,
            and dynamic parameters.
        """
        pass

    @abstractmethod
    def task_callback(self, task_opt_state: optax.OptState,
                      dynamic_params: dict
                      ) -> Tuple[optax.OptState, dict]:
        """
        Called after each inner adaptation step.

        Should return the updated task optimizer state and dynamic parameters.

        Parameters
        ----------
        task_opt_state : optax.OptState
            State of the task optimizer.
        dynamic_params : dict
            Dynamic parameters for the task.

        Returns
        -------
        Tuple[optax.OptState, dict]
            Updated task optimizer state and dynamic parameters.
        """
        pass

    @abstractmethod
    def update(self, meta_params: PyTree, meta_static: PyTree,
               meta_opt_state: optax.OptState, train_batch: Any,
               validation_batch: Any, task_steps: int, *,
               use_ift: bool = False, vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict
               ) -> Tuple[PyTree, PyTree, optax.OptState, OuterLosses,
                          OuterMetrics]:
        """
        Returns an updated meta learner state given the meta-batch.

        Parameters
        ----------
        meta_params : PyTree
            Meta-parameters of the model.
        meta_static : PyTree
            Static parameters of the base learner.
        meta_opt_state : optax.OptState
            State of the meta optimizer.
        train_batch : Any
            Training batch data.
        validation_batch : Any
            Validation batch data.
        task_steps : int
            Number of adaptation steps to perform.
        use_ift : bool, optional
            If True, uses the implicit function theorem to compute the meta-gradient,
            by default False.
        vec_invHess_fn : Callable, optional
            Function to compute the vector-inverse Hessian product, by default None.
            Necessary when `use_ift=True`.
        other_ad_kwargs : dict
            Additional arguments for the automatic differentiation

        Returns
        -------
        Tuple[PyTree, PyTree, optax.OptState, MetaLosses, MetaMetrics]
            Updated meta-parameters, static parameters, meta optimizer state,
            meta losses, and meta metrics.
        """
        pass


def meta_learn(
    meta_learner: AbstractMetaLearner,
    train_iterator_fn: Callable,
    validation_iterator_fn: Callable | None = None,
    batch_size: int = 1,
    outer_steps: int = 1,
    inner_steps: int = 1,
    log_every_n: int = None,
    use_ift: bool = False,
    vec_invHess_fn: Callable = None,
    **other_ad_kwargs: dict
) -> Tuple[eqx.Module, OuterLosses, OuterMetrics]:
    """
    Performs meta-learning using the provided train and validation iterators.

    Parameters
    ----------
    meta_learner : AbstractMetaLearner
        AbstractMetaLearner instance that implements the inner
        (adaptation) and outer (meta-learning) update logic.
    train_iterator_fn : Callable[[int], Iterator[PyTree]]
        Function that takes a batch_size parameter and returns an
        iterator over training tasks. Each iteration yields a PyTree
        containing batched
        training data (jax.Arrays/floats).
    validation_iterator_fn : Callable[[int], Iterator[PyTree]] | None
        Function that takes a batch_size parameter and returns an
        iterator over validation tasks. Each iteration yields a PyTree
        containing batched validation data (jax.Arrays/floats). If None,
        the training batch will be used for both adaptation and
        meta-update. Default: None
    batch_size : int, optional
        Number of tasks to process in parallel during meta-training.
        Default: 1
    outer_steps : int, optional
        Total number of outer loop steps to perform. Default: 1
    inner_steps : int, optional
        Number of adaptation steps to perform for each task. Default: 1
    log_every_n : int | None, optional
        Frequency of logging meta-learning progress. If None, will log
        approximately 10 times during training. Default: None

    Returns
    -------
    Tuple[eqx.Module, OuterLosses, OuterMetrics]
    - meta_learned_model: The meta-trained model
    - outer_losses: Array containing meta-losses recorded during training
    - outer_metrics: PyTree of metrics with containing outer metrics
    recorded during training

    Notes
    -----
    Memory usage scales with batch_size and inner_steps. If you
    encounter OOM errors, consider: - Reducing batch_size - Using
    gradient checkpointing if supported by the meta-learner - Reducing
    inner_steps

    Progress logging prints the current step and loss value. The
    frequency defaults to approximately 10 logs over the course of
    training, but can be customized using log_every_n.
    """

    outer_params, outer_static = eqx.partition(
        meta_learner.base_model, meta_learner.outer_filter
    )
    # Filter_jit does not trace non-array values i.e. task_steps
    outer_opt_state = meta_learner.outer_opt.init(outer_params)

    update = eqx.filter_jit(meta_learner.update)

    outer_losses = []
    outer_metrics_list = []

    train_iterator = train_iterator_fn(batch_size=batch_size)
    validation_iterator = (
        validation_iterator_fn(batch_size=batch_size)
        if validation_iterator_fn
        else None
    )

    # Default value
    if not log_every_n:
        log_every_n = max(1, outer_steps // 10)

    for step in range(outer_steps):
        train_batch = mtp.dataset.get_next(train_iterator)

        validation_batch = (
            mtp.dataset.get_next(validation_iterator)
            if validation_iterator
            else train_batch
        )

        (
            outer_params,
            outer_static,
            outer_opt_state,
            meta_loss,
            outer_metrics,
        ) = update(
            outer_params,
            outer_static,
            outer_opt_state,
            train_batch,
            validation_batch,
            inner_steps,
        )

        if step == 0 or step % log_every_n == 0 or step == outer_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        outer_losses.append(jnp.array(meta_loss))
        outer_metrics_list.append(outer_metrics)

    meta_learned_model = eqx.combine(outer_params, outer_static)

    outer_metrics = tree_stack(
        outer_metrics_list) if outer_metrics_list else None
    outer_losses = tree_stack(outer_losses) if outer_losses else None

    return meta_learned_model, outer_losses, outer_metrics


# =============================================================================
def combine_to_model(params, static):
    return eqx.combine(params, static)


def partition_model(model, filter):
    params, static = eqx.partition(model, filter)
    return params, static


def vectorize_task_loss_fn(single_task_loss_fn):
    """Vectorizes a scalar task loss function."""
    return eqx.filter_vmap(single_task_loss_fn, in_axes=(0, None, 0, None))


def vectorize_meta_loss_fn(single_meta_loss_fn):
    """Vectorizes a scalar meta loss function."""
    return eqx.filter_vmap(single_meta_loss_fn, in_axes=(0, None, 0, None, None))
