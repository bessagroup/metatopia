from typing import Callable

import equinox as eqx
import jax.random as jr
import jax.tree_util as jtu


key = jr.PRNGKey(0)
model = eqx.nn.MLP(1, 2, 3, 4, key=key)
where = lambda m: m.layers[-1]
inverse = False


def create_filter_spec(model: eqx.Module, where: Callable, inverse: bool):
    if not inverse:
        base_filter = jtu.tree_map(lambda _: False, model)
        filter_spec = eqx.tree_at(where, base_filter, replace=True)
    else:
        base_filter = jtu.tree_map(eqx.is_array, model)
        filter_spec = eqx.tree_at(where, base_filter, replace=False)

    return filter_spec


context_filter = create_filter_spec(model, where, inverse)

