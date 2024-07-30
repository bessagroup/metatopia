import equinox as eqx
import jax.numpy as jnp
import jax
import jax.tree as jt


class PyTree(eqx.Module):
    a: jax.Array
    b: jax.Array


batch_size = 10
tree = PyTree(a=jnp.zeros((batch_size, 3)), b=jnp.zeros((batch_size, 2)))

print(tree)

idx = 1
print(jt.map(lambda x: jnp.expand_dims(x[idx], axis=0), tree))
