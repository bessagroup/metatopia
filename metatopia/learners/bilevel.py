from typing import Any, Callable, Union, Tuple
import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner
from .utils import vec_inv_hessian_fn_cg, vec_inv_hessian_fn_broyden, vec_inv_hessian_fn_identity
from metatopia.utils.tree_utils import zeros_like
from equinox import AbstractVar

AxisSpec = Union[bool, Callable[[Any], bool]]


class BLOTuneInnerLR(AbstractMetaLearner):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "TuneInnerLR"

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

    def configure_task_with_meta_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        # This is not nice!!
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']
        # jax.debug.print("Lr is {x}", x=task_opt_state.hyperparams['learning_rate'])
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
               *,
               use_ift: bool = False,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics


class test_BLO_IFT(AbstractMetaLearner):
    """For testing purposes only.

    Assumes a particular structure of the model.
    See tests/test_IFT_grads.py for more details.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "testIFT"

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

    def configure_task_with_meta_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        # Insert hyper-param value into inner model
        model = eqx.tree_at(lambda x: x.inner_model.a, model,
                            jnp.array([meta_params.hyper_model['a']]))
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        return task_params, task_static, task_opt_state, {}

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               meta_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               *,
               use_ift: bool = True,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics


class BLOTO_TEST(AbstractMetaLearner):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    name: str = "tuneTO_test"

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

    def configure_task_with_meta_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # a. Scale task_params with hyper-params
        # task_params = jax.tree.map(lambda x: x*meta_params.hyper_model['init_scale'],
        #                            task_params)
        # b. Task opt learning rate
        task_opt_state = self.task_opt.init(task_params)
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']
        # c. Dynamic params of the task
        # dynamic_params = {'penalty': meta_params.hyper_model['simp_penalty'],
        #                   #   'delta_penalty': meta_params.hyper_model['init_simp_increment']
        #                   }
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def task_callback(self, task_opt_state, dynamic_params):
        # Update the penalty
        # dynamic_params['penalty'] += dynamic_params['delta_penalty']
        return task_opt_state, dynamic_params

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               meta_opt_state: optax.OptState,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               *,
               use_ift: bool = False,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics  # TODO: fix this
        return meta_params, meta_static, meta_opt_state, meta_loss, metrics

    # def compute_outer_loss(
    #     self,
    #     meta_params,
    #     meta_static,
    #     train_batch,
    #     task_steps,
    # ):
    #     """Outer loss for bilevel optimization.
    #     Used only for unrolled gradients.
    #     """
    #     # A. Transfer knowledge from outer to inner loop
    #     task_params, task_static, task_opt_state = self.outer_to_inner_interface(
    #         meta_params, meta_static
    #     )
    #     # B. Perform inner loop optimization
    #     _, task_losses, task_metrics = self.adapt(
    #         task_params,
    #         task_static,
    #         train_batch,
    #         task_steps,
    #         task_opt_state,
    #         self.autodiff_kwargs.get("first_order"),
    #         self.autodiff_kwargs.get("use_grad_checkpointing"),
    #     )
    #     # jax.debug.print("Task losses are {x}", x=task_losses)
    #     meta_loss = jnp.sum(task_losses[0, -1])  # Last task loss
    #     # task_metric = meta_params.hyper_model['inner_lr']
    #     return meta_loss, task_metrics

# AUTO_DIFF_MODES = {"UG-Basic": None,
#                    "IFT-CG": vec_inv_hessian_fn_cg,
#                    "IFT-Broyden": vec_inv_hessian_fn_broyden,
#                    "IFT-Identity": vec_inv_hessian_fn_identity
#                    }


# class AbstractBilevelOpt(AbstractMetaLearner):
#     """For Bilevel optimization using hyper-gradients

#     Note:
#     1. autodiff_mode: str = "UG-Basic" | "IFT-CG" | "IFT-Broyden" | "IFT-Identity"
#     2. autodiff_kwargs should not contain "mode" key
#     """
#     base_model: AbstractVar[eqx.Module]
#     task_opt: AbstractVar[optax.GradientTransformation]
#     meta_opt: AbstractVar[optax.GradientTransformation]
#     task_loss_fn: AbstractVar[Callable]
#     meta_loss_fn: AbstractVar[Callable]
#     task_filter: AbstractVar[PyTree[AxisSpec]]
#     meta_filter: AbstractVar[PyTree[AxisSpec]]
#     name: AbstractVar[str]

#     # Specifications for Metagradient estimation
#     inv_hessian_fn: Callable = None
#     autodiff_kwargs: dict = None

#     def __init__(
#         self,
#         base_model: eqx.Module,
#         task_opt: optax.GradientTransformation,
#         meta_opt: optax.GradientTransformation,
#         task_loss_fn: Callable,
#         meta_loss_fn: Callable,
#         task_filter: PyTree[AxisSpec] = eqx.is_array,
#         meta_filter: PyTree[AxisSpec] = eqx.is_array,
#         *,
#         autodiff_mode: str = "UG-Basic",
#         autodiff_kwargs: dict = None
#     ):
#         self.base_model = base_model
#         self.task_opt = eqxi.closure_to_pytree(task_opt)
#         self.meta_opt = eqxi.closure_to_pytree(meta_opt)
#         self.task_loss_fn = task_loss_fn
#         self.meta_loss_fn = meta_loss_fn
#         self.task_filter = task_filter
#         self.meta_filter = meta_filter

#         # Specific settings for Autodiff
#         self.autodiff_kwargs = autodiff_kwargs
#         self._set_autodiff_settings(autodiff_mode)

#     @property
#     def metagrad_estimation_fn(self) -> Callable:
#         """This function will be used in "update()" method."""
#         if "UG" in self.autodiff_kwargs.get('mode'):
#             return self._hypergrad_unrolled
#         else:
#             return self._hypergrad_ift

#     def __check_init__(self):
#         if "IFT" in self.autodiff_kwargs.get('mode'):
#             assert self.inv_hessian_fn is not None, \
#                 "vector - Inverse Hessian product function not provided"
#         elif "UG" in self.autodiff_kwargs.get('mode'):
#             # assert that compute_outer_loss is implemented
#             assert hasattr(self, 'compute_outer_loss'), \
#                 "func compute_outer_loss() is required for unrolling"
#         else:
#             raise ValueError("Invalid autodiff_mode")

#         return None

#     def _set_autodiff_settings(self, autodiff_mode):
#         self.inv_hessian_fn = AUTO_DIFF_MODES[autodiff_mode]
#         # add ad_mode into autodiff_kwargs
#         if self.autodiff_kwargs is None:
#             self.autodiff_kwargs = {}
#         else:
#             assert "mode" not in self.autodiff_kwargs, \
#                 "autodiff_kwargs should not contain 'mode' key"
#         self.autodiff_kwargs['mode'] = autodiff_mode
#         return None

#     def _hypergrad_unrolled(self, meta_params, meta_static, train_batch, task_steps):
#         """Compute hypergradient using unrolled gradients.

#         # TODO: Add ways to control unrolling
#         1. Truncted backpropagation
#         2. Forward unrolling using random vector estimation
#         """
#         (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
#             self.compute_outer_loss, has_aux=True
#         )(meta_params, meta_static, train_batch, task_steps)
#         return (meta_loss, metrics), meta_grad

#     def compute_outer_loss(
#         self,
#         meta_params: PyTree,
#         meta_static: PyTree,
#         train_batch: Any,
#         task_steps: int,
#     ) -> Tuple[float, Any]:
#         """Outer loss for bilevel optimization.
#         Used only for unrolled gradients.
#         """
#         pass

#     def _hypergrad_ift(self, meta_params, meta_static, train_batch, task_steps):
#         """Compute hypergradient using IFT approximations.
#         """
#         # PRE-REQUISITES
#         sample = train_batch

#         # a. Get task_details from outer loop
#         task_params, task_static, task_opt_state = self.outer_to_inner_interface(
#             meta_params, meta_static
#         )

#         # b. Get adapted task_params: TODO: Remove gradient checkpointing and other kwargs from here; No need to calculate final task loss
#         task_params_adapted, _, task_metrics = self.adapt(
#             task_params,
#             task_static,
#             train_batch,
#             task_steps,
#             task_opt_state)

#         # Update base model with adapted task_params
#         model = eqx.combine(task_params_adapted, task_static)
#         meta_params, meta_static = eqx.partition(model, self.meta_filter)

#         # c. Calculate the direct gradients - dL_meta/d_meta_params and dL_meta/d_task_params

#         def eval_outer_loss(meta_params, meta_static, task_param_perturb):
#             # get adapted task_params from model
#             task_params, task_static, _ = self.outer_to_inner_interface(
#                 meta_params, meta_static)
#             task_params = eqx.apply_updates(task_params, task_param_perturb)
#             # TODO: Metaloss can depend on meta_params as well
#             return jnp.sum(eqx.filter_vmap(self.meta_loss_fn, in_axes=(0, None, 0))(
#                 task_params, task_static, sample)[0])  # TO get scalar loss

#         # create a zero pertubation tree with the same structure as task_params
#         zero_perturb = zeros_like(task_params_adapted)
#         meta_loss, (direct_gradient, grad_outer_loss_task_params) = jax.value_and_grad(
#             eval_outer_loss, has_aux=False, argnums=(0, 2))(meta_params, meta_static, zero_perturb)

#         # d. Calculate the indirect gradients
#         task_grad_fn = jax.grad(eqx.filter_vmap(
#                                 self.task_loss_fn, in_axes=(0, None, 0)),
#                                 has_aux=True, argnums=0)
#         # d1. Compute v x H^-1, where v = dL_meta/d_task_params
#         vec_inv_hess_p = self.inv_hessian_fn(task_grad_fn, grad_outer_loss_task_params,
#                                              task_params_adapted, task_static, sample,
#                                              **self.autodiff_kwargs)

#         # d2. Compute M x v, where M = mixed partials and v = vec_inv_hess_p
#         def eval_inner_loss(meta_params, meta_static, task_param_perturb):
#             task_params, task_static, _ = self.outer_to_inner_interface(
#                 meta_params, meta_static)
#             task_params = eqx.apply_updates(task_params, task_param_perturb)
#             return jnp.sum(
#                 eqx.filter_vmap(self.task_loss_fn, in_axes=(0, None, 0))(
#                     task_params, task_static, sample)[0])

#         def task_grad_wrt_meta_params(task_params):
#             """The gradient of this function wrt task_params is the mixed partials."""
#             meta_params, meta_static = eqx.partition(
#                 eqx.combine(task_params, task_static), self.meta_filter)
#             grad = jax.grad(eval_inner_loss, has_aux=False, argnums=0)(
#                 meta_params, meta_static, zero_perturb)
#             return grad

#         indirect_gradient = eqx.filter_jvp(task_grad_wrt_meta_params,
#                                            (task_params_adapted,),
#                                            (vec_inv_hess_p, ))[1]

#         # e. Combine direct and indirect gradients
#         hypergrad = eqx.apply_updates(direct_gradient, indirect_gradient)
#         return (meta_loss, task_metrics), hypergrad

#     def update(
#         self,
#         meta_params: PyTree,
#         meta_static: PyTree,
#         meta_opt_state: optax.OptState,
#         train_batch: Any,
#         valid_batch: Any = None,
#         task_steps: int = 10,
#     ):
#         """
#         Returns an updated meta learner state.

#         Outer level optimization.

#         This function will be JIT compiled.
#         """
#         (meta_loss, metrics), meta_grad = self.metagrad_estimation_fn(
#             meta_params, meta_static, train_batch, task_steps
#         )
#         updates, meta_opt_state = self.meta_opt.update(
#             meta_grad, meta_opt_state
#         )
#         meta_params = eqx.apply_updates(meta_params, updates)
#         return meta_params, meta_static, meta_opt_state, meta_loss, metrics

#     @abstractmethod
#     def outer_to_inner_interface(self, meta_params: PyTree,
#                                  meta_static: PyTree
#                                  ) -> Tuple[PyTree, PyTree, optax.OptState]:
#         """Transfer knowledge from outer to inner loop
#         """
#         pass


# class BLOTO(AbstractBilevelOpt):
#     """Bilevel optimization for tuning inner learning rate.
#     """
#     base_model: eqx.Module
#     task_opt: optax.GradientTransformation
#     meta_opt: optax.GradientTransformation
#     task_loss_fn: Callable
#     meta_loss_fn: Callable
#     task_filter: PyTree[AxisSpec]
#     meta_filter: PyTree[AxisSpec]
#     name: str = "tuneTO"

#     # Specifications for Metagradient estimation
#     inv_hessian_fn: Callable = None
#     autodiff_kwargs: dict = None

#     def __init__(
#         self,
#         base_model: eqx.Module,
#         task_opt: optax.GradientTransformation,
#         meta_opt: optax.GradientTransformation,
#         task_loss_fn: Callable,
#         meta_loss_fn: Callable,
#         task_filter: PyTree[AxisSpec] = eqx.is_array,
#         meta_filter: PyTree[AxisSpec] = eqx.is_array,
#         *,
#         autodiff_mode: str = "UG-Basic",
#         autodiff_kwargs: dict = None
#     ):
#         self.base_model = base_model
#         self.task_opt = eqxi.closure_to_pytree(task_opt)
#         self.meta_opt = eqxi.closure_to_pytree(meta_opt)
#         self.task_loss_fn = task_loss_fn
#         self.meta_loss_fn = meta_loss_fn
#         self.task_filter = task_filter
#         self.meta_filter = meta_filter

#         # Specific settings for Autodiff
#         self.autodiff_kwargs = autodiff_kwargs
#         self._set_autodiff_settings(autodiff_mode)

#     def outer_to_inner_interface(self, meta_params, meta_static):
#         """Transfer knowledge from outer to inner loop
#         """
#         model = eqx.combine(meta_params, meta_static)  # Current model
#         task_params, task_static = eqx.partition(model, self.task_filter)
#         # Initialize task_opt_state
#         task_opt_state = self.task_opt.init(task_params)
#         # Transfer knowledge
#         # This is not nice!!
#         task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']

#         return task_params, task_static, task_opt_state

#     def compute_outer_loss(
#         self,
#         meta_params,
#         meta_static,
#         train_batch,
#         task_steps,
#     ):
#         """Outer loss for bilevel optimization.
#         Used only for unrolled gradients.
#         """
#         # A. Transfer knowledge from outer to inner loop
#         task_params, task_static, task_opt_state = self.outer_to_inner_interface(
#             meta_params, meta_static
#         )
#         # B. Perform inner loop optimization
#         _, task_losses, task_metrics = self.adapt(
#             task_params,
#             task_static,
#             train_batch,
#             task_steps,
#             task_opt_state,
#             self.autodiff_kwargs.get("first_order"),
#             self.autodiff_kwargs.get("use_grad_checkpointing"),
#         )
#         # jax.debug.print("Task losses are {x}", x=task_losses)
#         meta_loss = jnp.sum(task_losses[0, -1])  # Last task loss
#         # task_metric = meta_params.hyper_model['inner_lr']
#         return meta_loss, task_metrics
