import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jt


def value_and_jacrev(fun, has_aux=False):
    """Efficiently computes function with multiple outputs and their gradients.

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

    def value_and_jac_fn(x):
        # Get output and vjp function
        if has_aux:
            output, pullback, metrics = eqx.filter_vjp(fun, x, has_aux=True)
        else:
            output, pullback = eqx.filter_vjp(fun, x)
            metrics = None

        # Create identity matrix seed
        output_shapes = eqx.filter_eval_shape(
            lambda x: fun(x)[0] if has_aux else fun(x), x
        )
        output_treedef = jt.structure(output_shapes)
        n_outputs = len(jt.leaves(output_shapes))

        identity = jnp.eye(n_outputs)
        seed = jax.vmap(lambda l: jt.unflatten(output_treedef, leaves=l))(
            identity
        )

        # Calculate gradients by performing N pullbacks
        grads = jax.vmap(lambda x: pullback(x)[0])(seed)
        named_grads = jt.unflatten(output_treedef, leaves=grads)

        return (
            (output, named_grads, metrics)
            if has_aux
            else (output, named_grads)
        )

    return value_and_jac_fn


## Example usage
# Consider a function f: R^3 -> R^2
@eqx.filter_jit
def f(x):
    objective = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
    constraint = x[0] + x[1] + x[2] - 1
    msg = "whatever"  # tracked but not differentiated

    differentiated = {"objective": objective, "constraint": constraint}
    aux = {"msg": msg}
    return differentiated, aux


@eqx.filter_jit
def g(x):
    objective = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
    constraint = x[0] + x[1] + x[2] - 1

    differentiated = (objective, constraint)
    return differentiated


# Question: How can we efficiently calculate the value and gradient of
# the objective and constraint for an input x?

x = jnp.array([1.0, 2.0, 3.0])  # Primal input
output, grads, metrics = value_and_jacrev(f, has_aux=True)(x)
output2, grads2 = value_and_jacrev(g)(x)


print("Outputs:", output)
print("Output gradients:", grads)
print("Metrics:", metrics)

print("Outputs:", output2)
print("Output gradients:", grads2)
