from typing import Any, Callable, Union

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import optax
from jaxtyping import PyTree
import jax
from .base_learner import AbstractMetaLearner
from .utils import vec_inv_hessian_fn_cg, vec_inv_hessian_fn_broyden, vec_inv_hessian_fn_identity
from metatopia.utils.tree_utils import zeros_like

AxisSpec = Union[bool, Callable[[Any], bool]]

AUTO_DIFF_MODES = {"UnrolledGradients-Basic": None,
                   "IFT-CG": vec_inv_hessian_fn_cg,
                   "IFT-Broyden": vec_inv_hessian_fn_broyden,
                   "IFT-Identity": vec_inv_hessian_fn_identity 
                }


class BiLevelOpt(AbstractMetaLearner):
    """For Bilevel optimization using hyper-gradients
    """
    name: str = "bilevel_opt"
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree[AxisSpec]
    meta_filter: PyTree[AxisSpec]
    # Specifications for Hypergradient estimation
    inv_hessian_fn: callable = None
    autodiff_kwargs: dict = None
    first_order: bool = False
    use_grad_checkpointing: bool = True

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree[AxisSpec] = eqx.is_array,
        meta_filter: PyTree[AxisSpec] = eqx.is_array,
        *,
        autodiff_mode: str = "UnrolledGradients-Basic",
        autodiff_kwargs: dict = None,
        first_order: bool = False,
        use_grad_checkpointing: bool = True,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

        # Prev settings
        self.first_order = first_order
        self.use_grad_checkpointing = use_grad_checkpointing
        # Specific settings for Autodiff
        self.inv_hessian_fn = AUTO_DIFF_MODES[autodiff_mode]
        self.autodiff_kwargs = autodiff_kwargs

    def outer_loss(
        self,
        meta_params,
        meta_static,
        train_batch,
        task_steps,
    ):
        """Outer loss for bilevel optimization
        """
        # A. Transfer knowledge from outer to inner loop
        task_params, task_static, task_opt_state = self.outer_to_inner_interface(
            meta_params, meta_static
        )
        # B. Perform inner loop optimization
        _, task_losses, task_metrics = self.adapt(
            task_params,
            task_static,
            train_batch,
            task_steps,
            task_opt_state,
            self.first_order,
            self.use_grad_checkpointing,
        )
        # jax.debug.print("Task losses are {x}", x=task_losses)
        meta_loss = task_losses[0, -1].astype(float)  # Last loss in inner loop

        # task_metric = meta_params.hyper_model['inner_lr']
        return meta_loss, task_metrics
    
    def outer_to_inner_interface(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # Initialize task_opt_state
        task_opt_state = self.task_opt.init(task_params)
        # Transfer knowledge
        task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']  # This is not nice!!
        # jax.debug.print("Lr is {x}", x=task_opt_state.hyperparams['learning_rate'])
        return task_params, task_static, task_opt_state

    def get_hypergrad(self, meta_params, meta_static, train_batch, task_steps):
        """Compute hypergradient using either IFT or Unrolled Gradients.
        """
        # PRE-REQUISITES
        sample = train_batch

        # a. Get task_details from outer loop
        task_params, task_static, task_opt_state = self.outer_to_inner_interface(
            meta_params, meta_static
        )

        # b. Get adapted task_params: TODO: Remove gradient checkpointing and other kwargs from here; No need to calculate final task loss
        task_params_adapted, _, _ = self.adapt(
            task_params,
            task_static,
            train_batch,
            task_steps,
            task_opt_state)
        
        # Update base model with adapted task_params
        model = eqx.combine(task_params_adapted, task_static)
        meta_params, meta_static = eqx.partition(model, self.meta_filter)

        # c. Calculate the direct gradients - dL_meta/d_meta_params and dL_meta/d_task_params

        def eval_outer_loss(meta_params, meta_static, task_param_perturb):
            # get adapted task_params from model
            task_params, task_static, _ = self.outer_to_inner_interface(meta_params, meta_static)
            task_params = eqx.apply_updates(task_params, task_param_perturb)
            # TODO: Metaloss can depend on meta_params as well
            return jnp.sum(self.meta_loss_fn(task_params, task_static, sample)[0])  # TO get scalar loss
        
        # create a zero pertubation tree with the same structure as task_params
        zero_perturb = zeros_like(task_params)  
        direct_gradient, grad_outer_loss_task_params = jax.grad(
            eval_outer_loss, has_aux=False, argnums=(0, 2))(meta_params, meta_static, zero_perturb)
        
        # d. Calculate the indirect gradients        
        task_grad_fn = jax.grad(self.task_loss_fn, has_aux=True, argnums=0)
        # d1. Compute v x H^-1, where v = dL_meta/d_task_params
        vec_inv_hess_p = self.inv_hessian_fn(task_grad_fn, grad_outer_loss_task_params,
                                            task_params_adapted, task_static, sample,
                                            **self.autodiff_kwargs)
        
        # d2. Compute M x v, where M = mixed partials and v = vec_inv_hess_p
        def eval_inner_loss(meta_params, meta_static, task_param_perturb):
            task_params, task_static, _ = self.outer_to_inner_interface(meta_params, meta_static)
            task_params = eqx.add(task_params, task_param_perturb)
            return jnp.sum(self.task_loss_fn(task_params, task_static, sample)[0])
        
        def task_grad_wrt_meta_params(task_params, task_static):
            """The gradient of this function wrt task_params is the mixed partials."""
            meta_params, meta_static = eqx.partition(eqx.combine(task_params, task_static), self.meta_filter)
            grad = jax.grad(eval_inner_loss, has_aux=False, argnums=0)(meta_params, meta_static, zero_perturb)
            return grad

        indirect_gradient = jax.jvp(task_grad_wrt_meta_params,
                                    (task_params_adapted, task_static),
                                    (vec_inv_hess_p,))[1]
        
        # e. Combine direct and indirect gradients
        hypergrad = eqx.apply_updates(direct_gradient, indirect_gradient)
        return hypergrad


    def update(
        self,
        meta_params: PyTree,
        meta_static: PyTree,
        meta_opt_state: optax.OptState,
        train_batch: Any,
        validation_batch: Any = None,
        task_steps: int = 10,
    ):
        """
        Returns an updated meta learner state.

        Outer level optimization.
        """
        del validation_batch  # Unused

        (meta_loss, metrics), meta_grad = eqx.filter_value_and_grad(
            self.outer_loss, has_aux=True
        )(
            meta_params,
            meta_static,
            train_batch,
            task_steps,
        )

        updates, meta_opt_state = self.meta_opt.update(
            meta_grad, meta_opt_state
        )
        meta_params = eqx.apply_updates(meta_params, updates)

        return meta_params, meta_static, meta_opt_state, meta_loss, metrics
