"""Tests for the solver module

Issues:
[1] Second-order reverse-mode gradient check for 
    the compliance with respect to the density is failing.
"""
import jax.numpy as jnp
import pytest
from jax import config, vmap, jit, grad
from jax.test_util import check_grads
from metatopia.dataset.to.validation_problems import mbb_beam
from metatopia.solver import setup_solver_cvx_opt_ad_wrapped
from omegaconf import DictConfig

WORKING_TOLS = {
    "with_jvp": {
        "fwd":  # (atol, rtol)
        {"rho": (1e-5, 1e-3), "penalty": (1e-5, 1e-5)},
        # Deriving the rev-mode ad from fwd-mode ad automatically with JAX
        "rev":      # Note: Checking only first-order for rho
        {"rho": (1e-5, 1e-4), "penalty": (1e-5, 1e-5)},
    },
    "without_jvp": {
        # Cannot test forward-mode
        "fwd": {},
        # rev-over-rev for second-order is not finding the correct gradient
        "rev":
            {"rho": (1e-5, 1e-4), "penalty": (1e-5, 1e-5)},
    },
}

config.update("jax_enable_x64", True)


@pytest.fixture
def mbb_config_and_problem():
    """Basic configuration for testing"""
    width, height = 64, 32

    config = DictConfig(
        {
            "young": 1.0,
            "young_min": 1e-9,
            "poisson": 0.3,
            "Lx": 2.0,
            "Ly": 1.0,
            "Nx": width,
            "Ny": height,
            "penalty": 3.0,
        }
    )

    problem = mbb_beam(width, height, 0.5)
    return problem, config


def get_test_rhos(config, batch_size=10):
    """Helper function to generate test density arrays"""
    domain_shape = (config.Ny, config.Nx)
    rhos = jnp.ones((batch_size, *domain_shape))
    vfs = jnp.linspace(0.1, 1.0, batch_size)
    return rhos * vfs[:, None, None]


def setup_test_solver(config, with_jvp):
    """Helper function to set up solver with common configuration"""
    solver = setup_solver_cvx_opt_ad_wrapped(config, with_jvp=with_jvp)
    vmapped_solver = vmap(solver, in_axes=(0, None, None))
    return solver, vmapped_solver


@pytest.mark.parametrize("with_jvp", [True, False])
def test_solver_forward(mbb_config_and_problem, with_jvp):
    """Test forward pass of the solver"""
    problem, config = mbb_config_and_problem
    _, vmapped_solver = setup_test_solver(config, with_jvp)
    rhos = get_test_rhos(config)

    # JIT the solver
    vmapped_solver = jit(vmapped_solver)

    # Run the solver with different penalty values
    comps_at_penalty_1 = None
    for penalty in [1.0, 3.0]:
        compliances = vmapped_solver(rhos, problem, penalty)
        if penalty == 1.0:
            comps_at_penalty_1 = compliances
        assert compliances.shape == (
            rhos.shape[0],), "Output shape is incorrect"
        assert jnp.all(compliances > 0.0), "Compliance should be positive"
        assert jnp.all(
            jnp.diff(compliances) < 0.0
        ), "Compliance should decrease with volume fraction"

    # Check that the compliance with higher penalty is higher
    assert jnp.all(comps_at_penalty_1 <=
                   compliances), "Compliance should increase with penalty"

    return None


@pytest.mark.parametrize("with_jvp", [True, False])
def test_solver_gradients(mbb_config_and_problem, with_jvp,
                          test_rho_no=0):
    """Test gradients of the solver"""
    problem, config = mbb_config_and_problem
    solver, vmapped_solver = setup_test_solver(config, with_jvp=with_jvp)
    rhos = get_test_rhos(config)
    rho = rhos[test_rho_no]

    # JIT the solver
    solver = jit(solver)

    # Check gradient properties
    grad_x, grad_p = jit(grad(solver, argnums=(0, 2)))(
        rho, problem, config.penalty)
    assert grad_x.shape == rho.shape
    assert grad_p.shape == ()
    assert jnp.all(jnp.isfinite(
        grad_x)), "Gradient of compliance wrt x is not finite"
    # check all grads are negative
    assert jnp.all(grad_x <= 0), "Gradient of compliance wrt x is not negative"
    assert jnp.isfinite(grad_p), "Gradient of compliance wrt p is not finite"

    # Check using finite difference

    def comp_fn_p(p):
        return jnp.mean(solver(rho, problem, p))

    def comp_fn_x(x):
        return jnp.mean(solver(x, problem, config.penalty))

    if with_jvp:
        failed_test_flag = False
        # A. Check fwd mode for x
        # Get the tolerance
        atol, rtol = WORKING_TOLS["with_jvp"]["fwd"]["rho"]
        try:
            check_grads(comp_fn_x, (rho, ),
                        order=2, modes=["fwd"], rtol=rtol, atol=atol)
        except AssertionError as e:
            print("# !Gradient check for RHO FAILED in fwd mode")
            failed_test_flag = True

        # B. Check fwd mode for p
        atol, rtol = WORKING_TOLS["with_jvp"]["fwd"]["penalty"]
        try:
            check_grads(comp_fn_p, (config.penalty, ),
                        order=2, modes=["fwd"], rtol=rtol, atol=atol)
        except AssertionError as e:
            print("# ! Gradient check for P FAILED in fwd mode")
            failed_test_flag = True

        # C. Check rev mode for x
        atol, rtol = WORKING_TOLS["with_jvp"]["rev"]["rho"]
        try:
            check_grads(comp_fn_x, (rho, ),
                        order=1, modes=["rev"], rtol=rtol, atol=atol)
        except AssertionError as e:
            print("# Rev Gradient check for RHO FAILED in fwd mode")
            failed_test_flag = True

        # D. Check rev mode for p
        atol, rtol = WORKING_TOLS["with_jvp"]["rev"]["penalty"]
        try:
            check_grads(comp_fn_p, (config.penalty, ),
                        order=2, modes=["rev"], rtol=rtol, atol=atol)
        except AssertionError as e:
            print("# Rev gradient check for p FAILED in fwd mode")
            failed_test_flag = True

        if failed_test_flag:
            raise AssertionError("Gradient check failed for some cases")
    else:
        # E. Check rev mode for x
        atol, rtol = WORKING_TOLS["without_jvp"]["rev"]["rho"]
        try:
            check_grads(comp_fn_x, (rho, ),
                        order=1, modes=["rev"], rtol=rtol, atol=atol)
        except AssertionError as e:
            print("# Gradient check for RHO FAILED in rev mode")
            raise e

        # F. Check rev mode for p
        atol, rtol = WORKING_TOLS["without_jvp"]["rev"]["penalty"]
        try:
            check_grads(comp_fn_p, (config.penalty, ),
                        order=2, modes=["rev"], atol=atol, rtol=rtol)
        except AssertionError as e:
            print("# Gradient check for p FAILED in rev mode")
            raise e

    return None
