import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


jax.config.update("jax_enable_x64", True)


@eqx.filter_jit()
def f(x: jax.Array):
    return x**2


f_vmap = jax.vmap(f)

key = jr.PRNGKey(0)
n = 100_000
x = jr.normal(key, (n, 2))

f_vmap = jax.vmap(f)

t0 = time.time()

y = f_vmap(x)

t1 = time.time()

xs = jnp.reshape(x, (10, n // 10, 2))
y_c = jax.lax.map(f_vmap, xs)

t2 = time.time()

y_mean = jnp.mean(y)
y_c_mean = jnp.mean(y_c)
x_mean = jnp.mean(x)

print(f"Input mean: {x_mean: .5f}")
print(f"Output mean: {y_mean: .5f}")
print(f"Output mean (chunked): {y_c_mean: .5f}")

print(f"Standard: {t1-t0:.4e} \t Chunked: {t2-t1:.4e}")
