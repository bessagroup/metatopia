import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx


def tree_allclose(x, y, *, rtol=1e-5, atol=1e-8):
    return eqx.tree_equal(x, y, typematch=True, rtol=rtol, atol=atol)


@eqx.filter_jit
def solve_lineax(matrix, vector, solver):
    operator = lx.MatrixLinearOperator(matrix)
    solution = lx.linear_solve(operator, vector, solver, throw=False).value
    return solution


def assemble_and_solve(n: int, key: jr.PRNGKey):
    if jax.config.jax_enable_x64:  # pyright: ignore
        tol = 1e-10
    else:
        tol = 1e-4

    solver = lx.GMRES(atol=tol, rtol=tol, restart=1000)

    k1, k2 = jr.split(key)
    matrix = jr.normal(k1, (n, n))
    true_x = jr.normal(k2, (n,))
    b = matrix @ true_x
    lx_soln = solve_lineax(matrix, b, solver)
    res = jnp.linalg.norm(true_x - lx_soln)
    return lx_soln, res


if __name__ == "__main__":

    key = jr.key(1)
    size = 10_000

    for i in range(10):
        key, _ = jr.split(key)
        t0 = time.time()    
        sol, res = assemble_and_solve(size, key)
        t1 = time.time()
        print(f"Solving {size}×{size} dense system with GMRES")
        print(f"Time: {t1 - t0:.2f} s")
        print(f"Residual: {res:.2e}")
 

