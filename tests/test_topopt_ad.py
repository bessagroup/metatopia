from metatopia.solver import setup_solver_cvx_opt_ad_wrapped
from metatopia.dataset import mbb_beam
import pytest
import jax.numpy as jnp
import jax
import equinox as eqx
from omegaconf import DictConfig
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)


# @pytest.mark.parametrize("with_jvp", [True, False])
def test_topopt_ad(with_jvp):

    # create a dictconfig for testing
    cfg = DictConfig(
        {
            "young": 1.0,
            "poisson": 0.3,
            "Nx": 10,
            "Ny": 5,
            "Lx": 2,
            "Ly": 1,
            "penalty": 3.0,
            "young_min": 1e-9,
            "volfrac": 0.5,
        }
    )
    problem_sample = mbb_beam(width=cfg.Nx, height=cfg.Ny,
                              target_vf=cfg.volfrac)
    x_filtered = jnp.ones((cfg.Ny, cfg.Nx)) * cfg.volfrac
    # x_filtered = jax.random.uniform(
    #     jax.random.PRNGKey(0), (cfg.Ny, cfg.Nx), minval=0.0, maxval=1.0)
    # get the solver
    compliance_loss_fn = setup_solver_cvx_opt_ad_wrapped(cfg,
                                                         with_jvp=with_jvp)
    # # test the compliance loss
    jit_compliance_loss_fn = jax.jit(compliance_loss_fn)
    comp_val = jit_compliance_loss_fn(
        x_filtered, problem_sample, cfg.penalty)
    assert comp_val > 0.0
    # # Check the gradients
    grad_x, grad_p = jax.grad(jit_compliance_loss_fn, argnums=(0, 2))(
        x_filtered, problem_sample, cfg.penalty)
    assert grad_x.shape == x_filtered.shape
    assert grad_p.shape == ()
    assert jnp.all(jnp.isfinite(
        grad_x)), "Gradient of compliance wrt x is not finite"
    # check all grads are negative
    assert jnp.all(grad_x < 0), "Gradient of compliance wrt x is not negative"
    assert jnp.isfinite(grad_p), "Gradient of compliance wrt p is not finite"

    # Check using finite difference

    def comp_fn_p(p):
        return compliance_loss_fn(x_filtered, problem_sample, p)

    def comp_fn_x(x):
        return compliance_loss_fn(x, problem_sample, cfg.penalty)

    # Check for VJP mode
    if with_jvp:
        failed_test_flag = False
        # Check fwd mode for x
        try:
            check_grads(comp_fn_x, (x_filtered, ),
                        order=2, modes=["fwd"], rtol=1e-5)
            print("# Second order gradient check for x passed in fwd mode")
        except AssertionError as e:
            print("# Second order gradient check for x FAILED in fwd mode")
            failed_test_flag = True
        # Check fwd mode for p
        try:
            check_grads(comp_fn_p, (cfg.penalty, ),
                        order=2, modes=["fwd"])
            print("# Second order gradient check for p passed in fwd mode")
        except AssertionError as e:
            print("# Second order gradient check for p FAILED in fwd mode")
            failed_test_flag = True

        # Check rev mode for x
        try:
            check_grads(comp_fn_x, (x_filtered, ),
                        order=2, modes=["rev"], rtol=1e-5)
            print("# Second order gradient check for x passed in rev mode")
        except AssertionError as e:
            print("# Second order gradient check for x FAILED in rev mode")
            failed_test_flag = True

        # Check rev mode for p
        try:
            check_grads(comp_fn_p, (cfg.penalty, ),
                        order=2, modes=["rev"])
            print("# Second order gradient check for p passed in rev mode")
        except AssertionError as e:
            print("# Second order gradient check for p FAILED in rev mode")
            failed_test_flag = True

        if failed_test_flag:
            raise AssertionError("Gradient check failed for some cases")
    else:
        # Check rev mode for x
        try:
            check_grads(comp_fn_x, (x_filtered, ),
                        order=2, modes=["rev"], rtol=1e-1, atol=1e-5, eps=1e-8)
            print("# Second order gradient check for x passed")
        except AssertionError as e:
            print("# Second order gradient check for x FAILED")
            raise e
        # Check rev mode for p
        try:
            check_grads(comp_fn_p, (cfg.penalty, ),
                        order=1, modes=["rev"])
            print("# First order gradient check for p passed")
        except AssertionError as e:
            print("# First order gradient check for p FAILED")
            raise e


if __name__ == "__main__":
    test_topopt_ad(with_jvp=False)
