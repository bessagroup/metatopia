"""Automatic Differentiation utilities for bilevel optimization."""
import jax
import jax.numpy as jnp
import equinox as eqx
import jax.lax as lax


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


def _get_direct_meta_grads(meta_params, adapted_task_params,
                           task_static,
                           validation_batch,
                           dynamic_params,
                           meta_loss_fn):
    """
    Returns the direct meta gradients.
    """
    vampped_meta_loss_fn = eqx.filter_vmap(
        meta_loss_fn, in_axes=(0, None, 0, None, None))

    def scalar_meta_loss(meta_params, task_params):
        """Evaluates the meta-loss from meta_params.

        Computes: lambda, w* -> L_meta
        """
        meta_losses, meta_metrics = vampped_meta_loss_fn(
            task_params, task_static, validation_batch,
            dynamic_params, meta_params)
        return jnp.mean(meta_losses), meta_metrics

    grad_fn = jax.value_and_grad(scalar_meta_loss, has_aux=True,
                                 argnums=(0, 1))
    (loss, meta_metrics), (grad_meta, grad_param) = grad_fn(
        meta_params, adapted_task_params)
    return loss, meta_metrics, grad_meta, grad_param


def _eval_vec_inv_hess_prod(vec, vec_invHess_fn,
                            adapted_task_params, task_static,
                            train_batch, dynamic_params,
                            task_loss_fn,
                            **autodiff_kwargs):
    """
    Returns the vector inverse Hessian product.

    Notes:
    - Mean loss across the batch is used.
    TODO: Igor has to check this
    """
    # Define the task gradient function
    vmapped_task_loss_fn = eqx.filter_vmap(
        task_loss_fn, in_axes=(0, None, 0, None))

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


def _eval_vec_mixed_partial_prod(vec, task_params_adapted,
                                 task_static,
                                 train_batch, dynamic_params,
                                 task_loss_fn,
                                 configure_task_with_meta_params,
                                 meta_filter):
    vmapped_task_loss_fn = eqx.filter_vmap(
        task_loss_fn, in_axes=(0, None, 0, None))

    def scalar_task_loss(meta_params, meta_static):
        """Evaluates the task loss from meta_params.

        Computes: lambda -> L_task
        without inner loop adaptation.
        """
        (task_params, task_static, _,
            dynamic_params) = configure_task_with_meta_params(
            meta_params, meta_static)
        losses, _ = vmapped_task_loss_fn(
            task_params, task_static, train_batch, dynamic_params)
        return jnp.mean(losses, axis=0)

    def task_grad_wrt_meta_params(task_params):
        """The gradient of this function is the mixed partials.

        Computes: w -> dL_task/d_lambda
        """
        meta_params, meta_static = eqx.partition(
            eqx.combine(task_params, task_static), meta_filter)
        grad = jax.grad(scalar_task_loss, has_aux=False, argnums=0)(
            meta_params, meta_static)
        return grad

    indirect_gradient = eqx.filter_jvp(task_grad_wrt_meta_params,
                                       (task_params_adapted,),
                                       (vec, ))[1]
    return indirect_gradient


def _eval_full_hessian(task_params, task_static, train_batch,
                       dynamic_params, task_loss_fn):
    """Computes the full Hessian of the task loss."""
    # Define the task gradient function
    vmapped_task_loss_fn = eqx.filter_vmap(
        task_loss_fn, in_axes=(0, None, 0, None))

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


def vec_inv_hessian_fn_cg(grad_fn, vec,
                          *grad_fn_params,
                          **autodiff_kwargs):
    """Pending testing."""
    _, hvp_fn = jax.linearize(grad_fn, grad_fn_params)
    # Use CG to solve the linear system
    pass


def vec_inv_hessian_fn_neumann(grad_fn, vec,
                               *grad_fn_params,
                               **autodiff_kwargs):
    """Pending testing."""
    # hyper-params
    i = autodiff_kwargs.get("i", 3)
    inner_lr = autodiff_kwargs.get("inner_lr", 0.01)
    # Compute neumann series approx
    _, hvp_fn = jax.linearize(grad_fn, grad_fn_params)
    # Define the scan function

    def scan_fn(carry, _):
        vec, sum_p = carry
        vec -= inner_lr * hvp_fn(vec)
        sum_p += vec
        return (vec, sum_p), None

    # Initialize the carry: (current vector, sum_p)
    carry = (vec, vec)
    # Apply lax.scan
    (final_vec, sum_p), _ = lax.scan(scan_fn, carry, jnp.arange(i))
    return sum_p


def vec_inv_hessian_fn_broyden():
    pass


def vec_inv_hessian_fn_identity(grad_fn, vec,
                                *grad_fn_params,
                                **autodiff_kwargs):
    """Assumes that the Hessian is the identity matrix."""
    return vec
