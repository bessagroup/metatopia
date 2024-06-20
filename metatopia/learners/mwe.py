from typing import Callable, List

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


class BoundaryCondition(eqx.Module):
    location_fn: Callable
    value_fn: Callable

    def __call__(self, x):
        return jnp.where(self.location_fn(x), self.value_fn(x), x)


x = jr.uniform(key=jr.PRNGKey(0), shape=(20, 10))

print(x)

location_fn = lambda x: (x > 0.5)
value_fn = lambda x: 13.0

bc1 = BoundaryCondition(location_fn, value_fn)
# bc2 = BoundaryCondition(location_fn, value_fn)

print(eqx.filter_vmap(bc1)(x))
