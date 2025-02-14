"""Test helper functions used for IFT-based gradient computation.

Let us consider a 1D problem with single task.

Model: y = awx
Loss: L = (y - y_true)^2
Outer Loss: L_outer = L(w*, a) + a^2

Calculate the required partial gradients:
1. dL_outer / da = 2a [direct gradient]
2. dL_outer / dW* = 2ax(y - y_true)
3. d2_L / dw^2 = 2a^2 * x^2 [Hesssian]
4. dL / da = 2wx(y - y_true)
5. d2_L / dwda =  4aw.x^2 - 2xy_true


# TODO:
1. No need for container model.
     Just use the inner model + a field called hyper_model.

"""
import pytest
from hydra import compose, initialize
import jax
import jax.numpy as jnp
import equinox as eqx
from tests.linear_prob_conf import get_meta_learner_comps
from metatopia.learners.ad_utils import (_get_direct_outer_grads,
                                         _eval_vec_inv_hess_prod,
                                         _eval_vec_mixed_partial_prod,
                                         _eval_full_hessian)
# jax.config.update("jax_disable_jit", True)
jax.config.update("jax_enable_x64", True)


###############################################################################
# Loss functions
# ###############################################################################
def mse_loss_fn(params, static, sample):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(sample["x"])
    return jnp.mean((sample["y"] - pred) ** 2)


def inner_loss_fn(params, static, sample, dynamic_params=None):
    model = eqx.combine(params, static)
    loss = mse_loss_fn(params, static, sample)
    return loss, model.hyper_model['a']


def outer_loss_fn(params, static, sample, dynamic_params=None,
                  meta_params=None):
    mse_loss_at_inner_opt = mse_loss_fn(params, static, sample)
    loss = mse_loss_at_inner_opt + meta_params.hyper_model['a']**2
    return loss, None


def analytical_values(x, y_true, a, w):
    y = a * w * x
    L = (y - y_true) ** 2
    L_outer = L + a ** 2
    dL_outer_da = 2 * a
    dL_outer_dw = 2 * x * a * (y - y_true)
    d2_L_dw2 = 2 * a ** 2 * x ** 2
    dL_da = 2 * w * x * (y - y_true)
    d2_L_dwda = 4 * a * w * x ** 2 - 2 * x * y_true
    return L_outer, dL_outer_da, dL_outer_dw, d2_L_dw2, dL_da, d2_L_dwda


def test_ift_grad():
    # Initialize Hydra and load the configuration
    with initialize(config_path="conf"):
        cfg = compose(config_name="ift_test_conf")

    # data from the configuration
    task_steps = cfg.meta_train.inner_steps

    # Get the meta learner
    meta_learner_partial, train_batch, _ = get_meta_learner_comps(cfg)
    meta_learner = meta_learner_partial(
        inner_loss_fn=inner_loss_fn,
        outer_loss_fn=outer_loss_fn)

    # # Get the required AD settings
    # vec_invHess_fn = AUTODIFF_IFT_INV_HESS_FNS[vec_invHess_fn_key]

    # TESTS
    # Adapt the task parameters
    meta_params, meta_static = eqx.partition(
        meta_learner.base_model, meta_learner.outer_filter
    )
    # a. Get the adapted task parameters
    (task_params, task_static, task_opt_state,
        dynamic_params) = meta_learner.setup_inner_opt_params(
        meta_params, meta_static)
    (adapted_task_params, task_losses,
        task_metrics, dynamic_params) = meta_learner.adapt(
        task_params, task_static, train_batch, task_steps, task_opt_state,
        dynamic_params)
    # Update base model with adapted task_params
    model = eqx.combine(adapted_task_params, task_static)
    meta_params, meta_static = eqx.partition(model, meta_learner.outer_filter)

    # 0. Get the analytical values
    x = train_batch["x"].ravel()
    y_true = train_batch["y"].ravel()
    a = meta_params.hyper_model['a']
    w = adapted_task_params.inner_model.w.ravel()

    L_outer, grad_meta_calc, grad_param_calc, inner_hessian_calc, dL_da, mixed_partials_calc = analytical_values(
        x, y_true, a, w)

    # 1. Check the direct gradients & meta loss
    (meta_loss, meta_metrics,
     grad_meta, grad_param) = _get_direct_outer_grads(
        meta_params, adapted_task_params, task_static, train_batch,
        dynamic_params, meta_learner.outer_loss_fn)
    assert jnp.allclose(
        meta_loss, L_outer), "Meta loss mismatch"
    assert jnp.allclose(
        grad_meta.hyper_model['a'], grad_meta_calc), "Direct gradient w.r.t meta mismatch"
    assert jnp.allclose(
        grad_param.inner_model.w, grad_param_calc), "Direct gradient wr.t task mismatch"
    # 2. Check the Hessian
    full_hessian = _eval_full_hessian(
        adapted_task_params, task_static, train_batch, dynamic_params, meta_learner.inner_loss_fn)

    assert jnp.allclose(
        jax.flatten_util.ravel_pytree(full_hessian)[0].ravel(), inner_hessian_calc), "Hessian mismatch"

    # 3. Check the mixed partials
    vec = jax.tree.map(jnp.ones_like, adapted_task_params)
    mixed_partials = _eval_vec_mixed_partial_prod(
        vec, adapted_task_params, task_static,
        train_batch, dynamic_params, meta_learner.inner_loss_fn,
        meta_learner.setup_inner_opt_params, meta_learner.outer_filter)
    assert jnp.allclose(
        mixed_partials.hyper_model['a'], mixed_partials_calc), "Mixed partials mismatch"

    return None


# if __name__ == "__main__":
#     test_ift_grad()
