"""
Differentiable finite element solver for topology optimization.
"""

from .fem_cvxopt import setup_solver_cvx_opt_ad_wrapped


__all__ = ["setup_solver_cvx_opt_ad_wrapped"]
