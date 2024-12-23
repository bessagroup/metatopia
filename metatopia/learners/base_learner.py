"""
Main module for meta-learning.
"""

# Modules
# =============================================================================
from abc import abstractmethod
from typing import Any, Callable, Tuple, Union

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
from metatopia.utils import tree_extend, tree_stack


# Authorship and Credits
# =============================================================================
__author__ = "Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk)"
__credits__ = ["Igor Kuszczak"]
__status__ = "Stable"


# =============================================================================

class AbstractMetaLearner(eqx.Module, strict=True):
    base_model: AbstractVar[eqx.Module]
    task_opt: AbstractVar[optax.GradientTransformation]
    meta_opt: AbstractVar[optax.GradientTransformation]
    task_loss_fn: AbstractVar[Callable]
    meta_loss_fn: AbstractVar[Callable]
    task_filter: AbstractVar[PyTree[AxisSpec]]
    meta_filter: AbstractVar[PyTree[AxisSpec]]
    name: AbstractVar[str]

    """Abstract base class for meta-learning algorithms.
    
    Parameters
    ----------
    base_model : eqx.Module
        The model to be adapted to new tasks. Typically a neural network
        that serves as the base learner in the meta-learning process.
    task_opt : optax.GradientTransformation
        Optimizer used for adapting the base learner during the inner loop.
        Controls how the adaptable parameters are updated during task adaptation.
    meta_opt : optax.GradientTransformation
        Optimizer used for meta-learning. Controls how the meta-parameters
        are updated to improve the adaptation process across tasks.
    task_loss_fn : Callable
        Loss function used during the inner loop adaptation. Should have signature:
        (params, static, batch) -> (loss, metrics)
        where metrics contains the updated  metrics.
    meta_loss_fn : Callablehparams
        Loss function used for meta-optimization. Should have signature:
        (params, static, batch) -> (loss, metrics)
        Evaluates the performance of the adapted model.
    task_filter : PyTree[AxisSpec]
        PyTree of boolean or Callable values matching the structure of base_model.
        Determines which parameters are adapted in the inner loop.
        True/callable indicates parameters to be adapted.
    meta_filter : PyTree[AxisSpec]
        PyTree of boolean or Callable values matching the structure of base_model.
        Determines which parameters are meta-learned in the outer loop.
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
    
    """
    @abstractmethod
    def inject_meta_params_into_task(self,
                                     meta_params: PyTree,
                                     meta_static: PyTree
                                     ) -> Tuple[PyTree, PyTree, optax.OptState, dict]:
        """Configures the task optimization with meta parameters.

        Provides the link between the meta-parameters and the inner
        task optimization process. This function is used to inject
        parameters such as:
        - optimizer hyper-parameters (e.g. MetaSGD)
        - task-specific hyper-parameters (e.g. inner model initialization)

        This function is called once before each task optimization.

        This should return the task-parameters to be updated by the task optimizer
        as well as the task state, which contains the task-specific hyper-parameters
        and the task optimizer state, which can be updated during the task optimization.
        """
        pass

    @abstractmethod
    def task_callback(self, task_opt_state: optax.OptState,
                      dynamic_params: dict):
        """Called after each inner adaptation step.

        Should return the updated task optimizer state and dynamic parameters.
        """
        pass

    def adapt(
        self,
        task_params: PyTree,
        task_static: PyTree,
        batch: Any,
        task_steps: int,
        task_opt_state: optax.OptState,
        dynamic_params: dict,
        first_order: bool = False,
        use_grad_checkpointing: bool = False,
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

        Notes
        -----
        The task_loss_fn should return a tuple (loss, metrics), where metrics
        contains any additional information to be returned from the
        adaptation process.
        """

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
            # # TODO: Have to comment the following lines later for efficiency
            # # ...
            # final_loss, final_metrics = self.task_loss_fn(
            #     task_params, task_static, sample
            # )

            # losses = tree_extend(losses, final_loss)
            # metrics = tree_extend(metrics, final_metrics)
            # ...

            return task_params, task_static, losses, metrics

        # Perform the adaptation by vmapping over a batch
        adapted_params, _, losses, metrics = eqx.filter_vmap(
            _adapt, in_axes=(None, None, 0, None, None, None)
        )(task_params, task_static, batch, task_steps, task_opt_state,
          dynamic_params)

        # The losses here represent the losses at each step of inner loop
        return adapted_params, losses, metrics

    # [NOTE] This function is used to obtain meta gradients
    def adapt_and_evaluate(
        self,
        meta_params,
        meta_static,
        train_batch,
        validation_batch,
        task_steps,
        first_order=False,
        use_grad_checkpointing=False,
    ) -> Tuple[
        PyTree, PyTree, TaskLosses, TaskMetrics, MetaLosses, MetaMetrics
    ]:
        """
        Performs adaptation on a batch of tasks and evaluates the adapted model.
        """
        model = eqx.combine(meta_params, meta_static)
        task_params, task_static = eqx.partition(model, self.task_filter)
        task_opt_state = self.task_opt.init(task_params)

        task_params, task_losses, task_metrics = self.adapt(
            task_params,
            task_static,
            train_batch,
            task_steps,
            task_opt_state,
            first_order=first_order,
            use_grad_checkpointing=use_grad_checkpointing,
        )

        meta_losses, meta_metrics = eqx.filter_vmap(
            self.meta_loss_fn, in_axes=(0, None, 0)
        )(task_params, task_static, validation_batch)

        return (
            task_params,
            task_static,
            task_losses,
            task_metrics,
            meta_losses,
            meta_metrics,
        )

    @abstractmethod
    def update(
        self,
        meta_params: PyTree,
        meta_static: PyTree,
        meta_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any,
        task_steps: int,
    ) -> Tuple[PyTree, PyTree, optax.OptState, MetaLosses, MetaMetrics]:
        """
        Returns an updated meta learner state given the meta-batch.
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
) -> Tuple[eqx.Module, MetaLosses, MetaMetrics]:
    """Performs meta-learning using the provided meta-learner."""

    meta_params, meta_static = eqx.partition(
        meta_learner.base_model, meta_learner.meta_filter
    )
    meta_opt_state = meta_learner.meta_opt.init(meta_params)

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
