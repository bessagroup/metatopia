import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import equinox as eqx


class Problem(eqx.Module):
    x: jax.Array
    y: jax.Array
    a: float


def f_host(x, a):
    print("x in host is:", type(x))
    return a * np.sin(x).astype(x.dtype)

# Global definition
a = 1.0

def f(x):
    print("x in f(x, a) is:", type(x))
    a = 1.0
    result_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
    # The above refers to the global var
    return jax.pure_callback(f_host, result_shape, x, a)

def generate_problem(key: jr.PRNGKey):
    k1, k2, k3 = jr.split(key, 3)
    shape = (4, 1)

    x = jr.uniform(k1, shape)
    y = jr.uniform(k2, shape)
    a = jr.uniform(k3, ()) 
    return Problem(x, y, a)

def generate_and_solve(key):
    problem = generate_problem(key)
    return f(problem.x)

def main():
    key = jr.PRNGKey(0)
    sol = generate_and_solve(key)

    # Now let's vmap the random problem generation
    batch_size = 10
    keys = jr.split(key, batch_size)    
    sols = jax.vmap(generate_and_solve)(keys)

    print(f"Solutions shape: {sols.shape}.")

if __name__ == "__main__":
    # main()
    A = jnp.array([1, 2, 3])
    A_np = np.ravel(A)
    print(A_np)
    
