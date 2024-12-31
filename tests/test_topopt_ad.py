from metatopia.solver import setup_solver_cvx_opt_ad_wrapped
from metatopia.dataset import mbb_beam
import pytest
import jax.numpy as jnp
import jax
from omegaconf import DictConfig
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)


def test_topopt_ad(with_jvp=False):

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
    # x_filtered = jnp.ones((cfg.Ny, cfg.Nx)) * cfg.volfrac
    x_filtered = jax.random.uniform(
        jax.random.PRNGKey(0), (cfg.Ny, cfg.Nx), minval=0.0, maxval=1.0)
    # get the solver
    compliance_loss_fn = setup_solver_cvx_opt_ad_wrapped(cfg,
                                                         with_jvp=with_jvp)
    # # test the compliance loss
    comp_val = jax.jit(compliance_loss_fn)(
        x_filtered, problem_sample, cfg.penalty)
    assert comp_val > 0.0
    # # Check the gradients
    grad_x, grad_p = jax.grad(compliance_loss_fn, argnums=(0, 2))(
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
        check_grads(comp_fn_x, (x_filtered, ),
                    order=1, modes=["fwd", 'rev'], rtol=1e-3)
        print("# First order gradient check for x passed")

        check_grads(comp_fn_x, (x_filtered, ),
                    order=2, modes=["rev", "fwd"], rtol=5*1e-2, atol=1e-5,
                    eps=1e-4)
        print("# Second order gradient check for x passed")

        check_grads(comp_fn_p, (cfg.penalty, ),
                    order=1, modes=["fwd", 'rev'])
        print("# First order gradient check for p passed")

        check_grads(comp_fn_p, (cfg.penalty, ),
                    order=2, modes=["rev", "fwd"], rtol=1e-3)
        print("# Second order gradient check for p passed")
    else:
        check_grads(comp_fn_x, (x_filtered, ),
                    order=2, modes=["rev"], rtol=1e-1, atol=1e-5, eps=1e-8)
        print("# Second order gradient check for x passed")
        check_grads(comp_fn_p, (cfg.penalty, ),
                    order=1, modes=["rev"])
        print("# First order gradient check for p passed")


if __name__ == "__main__":
    test_topopt_ad(with_jvp=True)
