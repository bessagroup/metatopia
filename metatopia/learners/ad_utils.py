"""Automatic Differentiation utilities for bilevel optimization."""
import jax
import jax.numpy as jnp
import equinox as eqx
import jax.lax as lax


def wrap_to_bypass_ad(inner_opt_fn):
    """
    Makes the inner optimization function AD-invisible by treating it as identity.

    Args:
    - inner_opt_fn: The inner optimization function.

    Returns:
    - The wrapped inner optimization function that bypasses AD.

    Note:
    1. Assumes a particular signature for the inner optimization function.
    inner_opt_fn(params, static, sample, steps, opt_state, dynamic_params)
    -> (params, static, opt_state, dynamic_params), (loss, metrics)
    """
    @eqx.filter_custom_jvp
    def wrapper(*args):
        return inner_opt_fn(*args)

    @wrapper.def_jvp
    def wrapper_jvp(primals, tangents):
        # (params, static, sample,
        #  steps,
        #  opt_state,
        #  dynamic_params) = primals
        primal_out = wrapper(*primals)
        tangents_out = ((tangents[0], tangents[1],
                        tangents[4], tangents[5]), (None, None))
        return primal_out, tangents_out

    return wrapper


def _get_direct_outer_grads(outer_params, adapted_inner_params,
                            inner_static,
                            validation_batch,
                            dynamic_params,
                            outer_loss_fn):
    """
    Returns the direct outer gradients.
    """
    vampped_outer_loss_fn = eqx.filter_vmap(
        outer_loss_fn, in_axes=(0, None, 0, None, None))

    def scalar_outer_loss(outer_params, inner_params):
        """Evaluates the outer-loss from outer_params.

        Computes: lambda, w* -> L_outer
        """
        outer_losses, outer_metrics = vampped_outer_loss_fn(
            inner_params, inner_static, validation_batch,
            dynamic_params, outer_params)
        return jnp.mean(outer_losses), outer_metrics

    grad_fn = jax.value_and_grad(scalar_outer_loss, has_aux=True,
                                 argnums=(0, 1))
    (loss, outer_metrics), (grad_outer, grad_param) = grad_fn(
        outer_params, adapted_inner_params)
    return loss, outer_metrics, grad_outer, grad_param


def _eval_vec_inv_hess_prod(vec, vec_invHess_fn,
                            adapted_inner_params, inner_static,
                            train_batch, dynamic_params,
                            inner_loss_fn,
                            **autodiff_kwargs):
    """
    Returns the vector inverse Hessian product.

    Notes:
    - Mean loss across the batch is used.
    TODO: Igor has to check this
    """
    # Define the inner gradient function
    vmapped_inner_loss_fn = eqx.filter_vmap(
        inner_loss_fn, in_axes=(0, None, 0, None))

    def scalar_inner_loss(inner_params, inner_static, train_batch,
                          dynamic_params):
        """Evaluates the inner loss.

        Computes: w* -> L_inner
        """
        losses, aux = vmapped_inner_loss_fn(
            inner_params, inner_static, train_batch, dynamic_params)
        return jnp.mean(losses, axis=0), aux

    inner_grad_fn = jax.grad(scalar_inner_loss,
                             has_aux=True, argnums=0)
    # d1. Compute v x H^-1, where v = dL_outer/d_inner_params
    vec_inv_hess_p = vec_invHess_fn(inner_grad_fn, vec,
                                    adapted_inner_params, inner_static,
                                    train_batch, dynamic_params,
                                    **autodiff_kwargs)
    return vec_inv_hess_p


def _eval_vec_mixed_partial_prod(vec, inner_params_adapted,
                                 inner_static,
                                 train_batch, dynamic_params,
                                 inner_loss_fn,
                                 configure_inner_with_outer_params,
                                 outer_filter):
    vmapped_inner_loss_fn = eqx.filter_vmap(
        inner_loss_fn, in_axes=(0, None, 0, None))

    def scalar_inner_loss(outer_params, outer_static):
        """Evaluates the inner loss from outer_params.

        Computes: lambda -> L_inner
        without inner loop adaptation.
        """
        (inner_params, inner_static, _,
            dynamic_params) = configure_inner_with_outer_params(
            outer_params, outer_static)
        losses, _ = vmapped_inner_loss_fn(
            inner_params, inner_static, train_batch, dynamic_params)
        return jnp.mean(losses, axis=0)

    def inner_grad_wrt_outer_params(inner_params):
        """The gradient of this function is the mixed partials.

        Computes: w -> dL_inner/d_lambda
        """
        outer_params, outer_static = eqx.partition(
            eqx.combine(inner_params, inner_static), outer_filter)
        grad = jax.grad(scalar_inner_loss, has_aux=False, argnums=0)(
            outer_params, outer_static)
        return grad

    indirect_gradient = eqx.filter_jvp(inner_grad_wrt_outer_params,
                                       (inner_params_adapted,),
                                       (vec, ))[1]
    return indirect_gradient


def _eval_full_hessian(inner_params, inner_static, train_batch,
                       dynamic_params, inner_loss_fn):
    """Computes the full Hessian of the inner loss."""
    # Define the inner gradient function
    vmapped_inner_loss_fn = eqx.filter_vmap(
        inner_loss_fn, in_axes=(0, None, 0, None))

    def scalar_inner_loss(inner_params, inner_static, train_batch,
                          dynamic_params):
        """Evaluates the inner loss.

        Computes: w* -> L_inner
        """
        losses, aux = vmapped_inner_loss_fn(
            inner_params, inner_static, train_batch, dynamic_params)
        return jnp.mean(losses, axis=0), aux

    inner_hess_fn = eqx.filter_hessian(scalar_inner_loss,
                                       has_aux=True)
    hess, _ = inner_hess_fn(inner_params, inner_static, train_batch,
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
