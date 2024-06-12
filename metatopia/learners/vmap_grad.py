import jax
import jax.numpy as jnp
import jax.random as jr


def f(x):
    sins = jnp.sin(x)
    return jnp.mean(sins)


key = jr.PRNGKey(0)
x = jr.normal(key=key, shape=(1000, 2))

f_vmap = jax.vmap(f)
reduced_f_vmap = 

value, grad = jax.value_and_grad(f_vmap)(x)

print("Value:", value)
print("Gradient:", grad)
