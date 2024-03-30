import jax
from jax import tree_util as jtu
import jax.numpy as jnp
import equinox as eqx
import optimistix as optx
import optax
import lineax as lx

def rosenbrock(x, args):
    a, b = args
    return (a - x[0])**2 + b * (x[1] - x[0]**2)**2

adam = optx.OptaxMinimiser(optax.adam(1e-2), rtol=1e-12, atol=1e-12)

def optimise(x0, a, b):
    args = (x0, a, b)
    sol = optx.minimise(rosenbrock, adam, y0=x0, args=(a, b), max_steps=1000, throw=False, adjoint=optx.ImplicitAdjoint(linear_solver=lx.CG(rtol=1e-12, atol=1e-12)))
    return sol.value

def multi_optimise(x0, a, b):
    # Given multiple starting points, calculate the corresponding solutions
    # and return the mean solution
    sols = jax.vmap(optimise, in_axes=(0, None, None))(x0, a, b)
    sols_norm = jtu.tree_map(lambda x: jnp.sum(x**2, axis=1), sols)
    mean_sol = jtu.tree_map(lambda x: x.mean(axis=0), sols_norm)

    return mean_sol


if __name__ == '__main__':
    # 10 different random starting points
    key = jax.random.PRNGKey(0)
    batch_size = 100
    x0s = jax.random.uniform(key, (batch_size, 2,))
    a, b= 1., 2.
    
    # Derivatives w.r.t the b argument
    mean_sol, mean_grad = jax.value_and_grad(multi_optimise)(x0s, a, b)

    # Global minimum is at (a, a**2)

    print("Mean solution: ", mean_sol)
    print("Gradients w.r.t a: ", mean_grad) # Should be  == -1/(2a)
