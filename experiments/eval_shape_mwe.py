import jax 
import jax.numpy as jnp
import equinox as eqx


def loss_fn(x, D):
    return x**2, {"x": x, "D": D}

x = 10.0
D = 1.0

print(eqx.filter_eval_shape(loss_fn, x, D)[-1])
import jax.tree as jt

print(jt.map(lambda x: jnp.zeros_like(x), eqx.filter_eval_shape(loss_fn, x, D)[-1]))