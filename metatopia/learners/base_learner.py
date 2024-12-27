"""
Main module for meta-learning.

Checks required by Igor
1. Should we vamp over teh dynamic_params when calculating the meta_loss?
2. Threading dynamic_params through the task_loss_fn and meta_loss_fn
3. Should we average the meta-losses/task-losses across the batch?
   - Currently, we are averaging the losses across the batch.
   - 
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Tuple, Union, NamedTuple
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optax
from equinox import AbstractVar
from jaxtyping import Array, Float, PyTree
import metatopia as mtp

# Custom types
from metatopia._custom_types import (
    AxisSpec,
    MetaLosses,
    MetaMetrics,
    TaskLosses,
    TaskMetrics,
)
from metatopia.utils import tree_stack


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
    base_model: AbstractVar[eqx.Module]
    task_opt: AbstractVar[optax.GradientTransformation]
    meta_opt: AbstractVar[optax.GradientTransformation]
    task_loss_fn: AbstractVar[Callable]
    meta_loss_fn: AbstractVar[Callable]
    task_filter: AbstractVar[PyTree[AxisSpec]]
    meta_filter: AbstractVar[PyTree[AxisSpec]]
    name: AbstractVar[str]

    """
    Abstract base class for meta-learning algorithms.

    Parameters
    ----------
    base_model : eqx.Module
        The model to be adapted to new tasks. Typically a neural network
        that serves as the base learner in the meta-learning process.
    task_opt : optax.GradientTransformation
        Optimizer used for adapting the base learner during the inner loop.
    meta_opt : optax.GradientTransformation
        Optimizer used for meta-learning. Controls how the meta-parameters
        are updated to improve the adaptation process across tasks.
    task_loss_fn : Callable
        Loss function used during the inner loop adaptation.
        Should have signature:
        (params, static, batch, dynamic_params) -> (loss, metrics)
        where metrics contains the updated metrics.
    meta_loss_fn : Callable
        Loss function used for meta-optimization. Should have signature:
        (params, static, batch, dynamic_params, meta_params) -> (loss, metrics)
        Evaluates the performance of the adapted model.
    task_filter : PyTree[AxisSpec]
        PyTree of boolean or Callable values matching the structure
        of base_model. Determines which parameters are adapted
        in the inner loop.
        True/callable indicates parameters to be adapted.
    meta_filter : PyTree[AxisSpec]
        PyTree of boolean or Callable values matching the structure
        of base_model.Determines which parameters are meta-learned
        in the outer loop.
        True/callable indicates parameters to be meta-learned.
    name : str
        Identifier for the meta-learning algorithm.

    Notes
    -----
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

    def adapt(
        self,
        task_params: PyTree,
        task_static: PyTree,
        batch: Any,
        task_steps: int,
        task_opt_state: optax.OptState,
        dynamic_params: dict,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
        truncated_unroll: bool = False,
        unrolled_last_steps: int = 1,
    ) -> Tuple[PyTree, PyTree, jax.Array, TaskMetrics]:
        """
        Adapt the base learner to a batch of tasks.

        Parameters
        ----------
        task_params : PyTree
            Initial learnable parameters of the base learner.
        task_static : PyTree
            Static parameters of the base learner.
        batch : Any
            Batch of task data to adapt to. First dimension is the batch dimension.
        task_steps : int
            Number of adaptation steps to perform.
        first_order : bool, optional
            If True, uses first-order approximation by stopping gradients through
            the adaptation process, by default False.
        use_grad_checkpointing : bool, optional
            If True, uses gradient checkpointing to reduce memory usage at the cost
            of increased computation time, by default False.
        truncated_unroll : bool, optional
            If True, uses truncated backpropagation through time, by default False.
        unrolled_last_steps : int, optional
            Number of steps to unroll the last steps of the adaptation process,
            by default 1 for truncated backpropagation.

        Notes
        -----
        The task_loss_fn should return a tuple (loss, metrics), where metrics
        contains any additional information to be returned from the
        adaptation process.
        """
        # def _adapt_new(task_params: PyTree,
        #                task_static: PyTree,
        #                sample: Any,
        #                task_steps: int,
        #                task_opt_state: optax.OptState,
        #                dynamic_params: dict):
        #     if truncated_unroll:
        #         num_steps_to_run = task_steps - unrolled_last_steps
        #         # Run the first steps
        #         (task_params, opt_state, dynamic_params), (
        #             loss,
        #             metrics,
        #         ) = _adapt(
        #             task_params, task_static, sample,
        #             jax.lax.stop_gradient(num_steps_to_run),
        #             jax.lax.stop_gradient(task_opt_state),
        #             jax.lax.stop_gradient(dynamic_params)
        #         )
        #         # Run the last steps
        #         (task_params, opt_state, dynamic_params), (
        #             loss,
        #             metrics,
        #         ) = _adapt(
        #             task_params, task_static, sample,
        #             unrolled_last_steps,
        #             task_opt_state,
        #             dynamic_params
        #         )
        #     else:
        #         (task_params, opt_state, dynamic_params), (
        #             loss,
        #             metrics,
        #         ) = _adapt(
        #             task_params, task_static, sample,
        #             task_steps,
        #             task_opt_state,
        #             dynamic_params
        #         )
        #     return task_params, task_static, loss, metrics, dynamic_params

        def _adapt(
            task_params: PyTree,
            task_static: PyTree,
            sample: Any,
            task_steps: int,
            task_opt_state: optax.OptState,
            dynamic_params: dict
        ):
            """
            Single task adaptation.

            Iterates a task-specific model through a batch of data for a fixed number
            of steps, updating the model parameters using the task_opt optimizer.
            """

            def scan_fn(carry, _):
                task_params, opt_state, dynamic_params = carry
                (loss, metrics), grads = eqx.filter_value_and_grad(
                    self.task_loss_fn, has_aux=True)(
                    task_params, task_static, sample,
                    dynamic_params)

                if first_order:
                    grads = jax.lax.stop_gradient(grads)

                updates, opt_state = self.task_opt.update(grads,
                                                          opt_state)
                task_params = eqx.apply_updates(task_params, updates)
                # update the hyper-parameters
                opt_state, dynamic_params = self.task_callback(
                    opt_state, dynamic_params)
                return (task_params, opt_state, dynamic_params), (
                    loss,
                    metrics,
                )

            (task_params, task_opt_state, dynamic_params), (losses, metrics) = eqxi.scan(
                scan_fn,
                (task_params, task_opt_state, dynamic_params),
                None,
                length=task_steps,
                kind=("checkpoint" if use_grad_checkpointing else "lax"),
            )
            return task_params, task_static, losses, metrics, dynamic_params

        # Perform the adaptation by vmapping over a batch
        adapted_params, _, losses, metrics, dynamic_params = eqx.filter_vmap(
            _adapt, in_axes=(None, None, 0, None, None, None)
        )(task_params, task_static, batch, task_steps, task_opt_state,
          dynamic_params)

        # The losses here represent the losses at each step of inner loop
        return adapted_params, losses, metrics, dynamic_params

    def _get_direct_meta_grads(self, meta_params, adapted_task_params,
                               task_static,
                               validation_batch,
                               dynamic_params):
        """
        Returns the direct meta gradients.
        """
        def scalar_meta_loss(meta_params, task_params):
            """Evaluates the meta-loss from meta_params.

            Computes: lambda, w* -> L_meta
            """
            vampped_meta_loss_fn = eqx.filter_vmap(
                self.meta_loss_fn, in_axes=(0, None, 0, None, None))
            meta_losses, meta_metrics = vampped_meta_loss_fn(
                task_params, task_static, validation_batch,
                dynamic_params, meta_params)
            return jnp.sum(jnp.mean(meta_losses, axis=0)), meta_metrics

        grad_fn = jax.value_and_grad(scalar_meta_loss, has_aux=True,
                                     argnums=(0, 1))
        (loss, meta_metrics), (grad_meta, grad_param) = grad_fn(
            meta_params, adapted_task_params)
        return loss, meta_metrics, grad_meta, grad_param

    def _eval_full_hessian(self, task_params, task_static, train_batch,
                           dynamic_params):
        """Computes the full Hessian of the task loss."""
        # Define the task gradient function
        vmapped_task_loss_fn = eqx.filter_vmap(
            self.task_loss_fn, in_axes=(0, None, 0, None))

        def scalar_task_loss(task_params, task_static, train_batch,
                             dynamic_params):
            """Evaluates the task loss.

            Computes: w* -> L_task
            """
            losses, aux = vmapped_task_loss_fn(
                task_params, task_static, train_batch, dynamic_params)
            return jnp.mean(losses, axis=0), aux

        task_hess_fn = eqx.filter_hessian(scalar_task_loss,
                                          has_aux=True)
        hess, _ = task_hess_fn(task_params, task_static, train_batch,
                               dynamic_params)
        return hess

    def _eval_vec_inv_hess_prod(self, vec, vec_invHess_fn,
                                adapted_task_params, task_static,
                                train_batch, dynamic_params,
                                **autodiff_kwargs):
        """
        Returns the vector inverse Hessian product.

        Notes:
        - Mean loss across the batch is used.
        TODO: Igor has to check this
        """
        # Define the task gradient function
        vmapped_task_loss_fn = eqx.filter_vmap(
            self.task_loss_fn, in_axes=(0, None, 0, None))

        def scalar_task_loss(task_params, task_static, train_batch,
                             dynamic_params):
            """Evaluates the task loss.

            Computes: w* -> L_task
            """
            losses, aux = vmapped_task_loss_fn(
                task_params, task_static, train_batch, dynamic_params)
            return jnp.mean(losses, axis=0), aux

        task_grad_fn = jax.grad(scalar_task_loss,
                                has_aux=True, argnums=0)
        # d1. Compute v x H^-1, where v = dL_meta/d_task_params
        vec_inv_hess_p = vec_invHess_fn(task_grad_fn, vec,
                                        adapted_task_params, task_static,
                                        train_batch, dynamic_params,
                                        **autodiff_kwargs)
        return vec_inv_hess_p

    def _eval_vec_mixed_partial_prod(self, vec, task_params_adapted,
                                     task_static,
                                     train_batch, dynamic_params):
        vmapped_task_loss_fn = eqx.filter_vmap(
            self.task_loss_fn, in_axes=(0, None, 0, None))

        def scalar_task_loss(meta_params, meta_static):
            """Evaluates the task loss from meta_params.

            Computes: lambda -> L_task
            without inner loop adaptation.
            """
            (task_params, task_static, _,
             dynamic_params) = self.configure_task_with_meta_params(
                meta_params, meta_static)
            losses, _ = vmapped_task_loss_fn(
                task_params, task_static, train_batch, dynamic_params)
            return jnp.mean(losses, axis=0)

        def task_grad_wrt_meta_params(task_params):
            """The gradient of this function is the mixed partials.

            Computes: w -> dL_task/d_lambda
            """
            meta_params, meta_static = eqx.partition(
                eqx.combine(task_params, task_static), self.meta_filter)
            grad = jax.grad(scalar_task_loss, has_aux=False, argnums=0)(
                meta_params, meta_static)
            return grad

        indirect_gradient = eqx.filter_jvp(task_grad_wrt_meta_params,
                                           (task_params_adapted,),
                                           (vec, ))[1]
        return indirect_gradient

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
         grad_meta, grad_param) = self._get_direct_meta_grads(
            meta_params, adapted_task_params, task_static, validation_batch,
            dynamic_params)
        # c. Get the vec - inverse Hessian product
        vec = grad_param
        vec_inv_hess_p = self._eval_vec_inv_hess_prod(
            vec, vec_invHess_fn, adapted_task_params, task_static,
            train_batch, dynamic_params, **other_ad_kwargs)
        # d. Get the vec - mixed partials product
        vec = vec_inv_hess_p
        indirect_grad = self._eval_vec_mixed_partial_prod(
            vec, adapted_task_params, task_static, train_batch,
            dynamic_params)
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
                                  ) -> Tuple[MetaLosses, MetaAuxData]:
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
        vmapped_meta_loss_fn = eqx.filter_vmap(
            self.meta_loss_fn, in_axes=(0, None, 0, None, None))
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
               ) -> Tuple[PyTree, PyTree, optax.OptState, MetaLosses,
                          MetaMetrics]:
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
    validation_iterator_fn: Callable,
    batch_size: int = 1,
    meta_steps: int = 1,
    task_steps: int = 1,
    log_every_n: int = None,
    use_ift: bool = False,
    vec_invHess_fn: Callable = None,
    **other_ad_kwargs: dict
) -> Tuple[eqx.Module, MetaLosses, MetaMetrics]:
    """Performs meta-learning using the provided meta-learner."""

    meta_params, meta_static = eqx.partition(
        meta_learner.base_model, meta_learner.meta_filter
    )
    meta_opt_state = meta_learner.meta_opt.init(meta_params)
    # Filter_jit does not trace non-array values i.e. task_steps
    update = eqx.filter_jit(meta_learner.update)

    meta_losses = []
    metrics_list = []

    train_iterator = train_iterator_fn(batch_size=batch_size)
    validation_iterator = validation_iterator_fn(batch_size=batch_size)
    # Default value
    if not log_every_n:
        log_every_n = max(1, meta_steps // 10)

    for step in range(meta_steps):
        train_batch = mtp.dataset.get_next(train_iterator)
        validation_batch = mtp.dataset.get_next(validation_iterator)
        meta_params, meta_static, meta_opt_state, meta_loss, metrics = update(
            meta_params,
            meta_static,
            meta_opt_state,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs,
        )

        if step == 0 or step % log_every_n == 0 or step == meta_steps - 1:
            mtp.logger.info(f"Step: {step:<5} Loss: {meta_loss:.5f}")

        meta_losses.append(jnp.array(meta_loss))
        metrics_list.append(metrics)

    meta_learned_model = eqx.combine(meta_params, meta_static)

    if metrics_list:
        metrics = tree_stack(metrics_list)

    if meta_losses:
        meta_losses = tree_stack(meta_losses)

    return meta_learned_model, meta_losses, metrics
