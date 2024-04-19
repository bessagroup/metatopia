import json

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

# def make(*, key, size, width, depth, use_tanh=False):
#     if use_tanh:
#         activation = jnp.tanh
#     else:
#         activation = jax.nn.relu
#     # (This is not meant to be a realistically useful model.)
#     return eqx.nn.MLP(
#         in_size=size,
#         out_size=1,
#         width_size=width,
#         depth=depth,
#         activation=activation,
#         key=key,
#     )

# hyperparameters = {"size": 5, "width": 10, "depth": 3, "use_tanh": True}
# model = make(key=jr.PRNGKey(0), **hyperparameters)

filter_1 = lambda x, y: x**2 + y
filter_2 = lambda x, y: x + 3 + y

filters = [filter_1, filter_2]

from functools import reduce, partial

x = 5.0
y = 1.0

filter_chain = partial(reduce, lambda x, f: f(x, y), filters)
print(filter_chain(x))

# Apply filters in a sequence
