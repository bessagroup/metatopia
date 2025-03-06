from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jt
from jax._src.api import _jacrev_unravel, _std_basis


def value_and_jacrev(fun, has_aux=False):
    """Efficiently computes function with multiple outputs and their gradients.
    Based on the built-in jacobian, but considers a special case with single
    differentiated input.

    Parameters
    ----------
    fun : Callable
        Function that takes a single array argument and returns either:
        - A PyTree of scalar outputs
        - A tuple (PyTree of scalar outputs, auxiliary data) if has_aux=True
    has_aux : bool, optional
        Whether the function returns auxiliary data, by default False

    Returns
    -------
    Callable
        Function that takes the same argument as fun and returns either:
        - Tuple (outputs, gradients)
        - Tuple (outputs, gradients, auxiliary) if has_aux=True
        where gradients is a PyTree matching the structure of outputs

    """

    def wrap_outputs(fn):
        def wrapped(x):
            out = fn(x)
            if has_aux:
                diff, aux = out
                diff = jt.map(jnp.asarray, diff)
                return diff, aux
            else:
                return jt.map(jnp.asarray, out)

        return wrapped

    fun = wrap_outputs(fun)

    def value_and_jac_fn(x):
        # Get output and vjp function
        if has_aux:
            output, pullback, metrics = eqx.filter_vjp(fun, x, has_aux=True)
        else:
            output, pullback = eqx.filter_vjp(fun, x)
            metrics = None

        # Calculate gradients by performing N pullbacks
        jac = jax.vmap(pullback)(_std_basis(output))[0]

        jac_tree = jt.map(partial(_jacrev_unravel, output), x, jac)
        jac_tree = jt.transpose(jt.structure(x), jt.structure(output), jac_tree)

        return (output, jac_tree, metrics) if has_aux else (output, jac_tree)

    return value_and_jac_fn


# ## Example usage
# # Consider a function f: R^3 -> R^2
# @eqx.filter_jit
# def f(x):
#     objective = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
#     constraint = x[0] + x[1] + x[2] - 1
#     msg = "whatever"  # tracked but not differentiated

#     differentiated = {"objective": objective, "constraint": constraint}
#     aux = {"msg": msg}
#     return differentiated, aux


# @eqx.filter_jit
# def g(x):
#     objective = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
#     constraint = x[0] + x[1] + x[2] - 1

#     differentiated = (objective, constraint)
#     return differentiated


# # Question: How can we efficiently calculate the value and gradient of
# # the objective and constraint for an input x?

# x = jnp.array([1.0, 2.0, 3.0])  # Primal input
# output, grads, metrics = value_and_jacrev(f, has_aux=True)(x)
# output2, grads2 = value_and_jacrev(g)(x)


# print("Outputs:", output)
# print("Output gradients:", grads)
# print("Metrics:", metrics)

# print("Outputs:", output2)
# print("Output gradients:", grads2)


import jax.random as jr


def neural_fn(params, static):
    mlp = eqx.combine(params, static)

    loss = mlp(
        jnp.array([1.0]).reshape(
            1,
        )
    )
    loss = jnp.mean(loss)
    loss2 = jnp.mean(loss**2)

    jax.debug.print("Loss: {x}", x=loss)

    return {"loss": loss, "loss2": loss2}


mlp = eqx.nn.MLP(1, 1, 2, 2, key=jr.key(0))
params, static = eqx.partition(mlp, eqx.is_array)


output, grads = value_and_jacrev(lambda p: neural_fn(p, static), has_aux=False)(params)


# print(jax.jacrev(neural_fn)(params, static))

print(grads)
