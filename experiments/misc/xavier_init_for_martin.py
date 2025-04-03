from typing import Callable

import equinox as eqx
import jax.nn as jnn
import jax.random as jr
import jax.tree as jt


def initialize_linear_layers(
    model: eqx.Module, weight_init_fn: Callable, bias_init_fn, key: jr.PRNGKey
):
    is_linear = lambda x: isinstance(x, eqx.nn.Linear)

    get_weights = lambda m: [
        x.weight for x in jt.leaves(m, is_leaf=is_linear) if is_linear(x)
    ]
    get_biases = lambda m: [
        x.bias for x in jt.leaves(m, is_leaf=is_linear) if is_linear(x)
    ]

    weights = get_weights(model)
    biases = get_biases(model)

    wkey, bkey = jr.split(key)

    new_weights = [
        weight_init_fn(subkey, weight.shape, weight.dtype)
        for weight, subkey in zip(weights, jr.split(wkey, len(weights)))
    ]
    new_biases = [
        bias_init_fn(subkey, bias.shape, bias.dtype)
        for bias, subkey in zip(biases, jr.split(bkey, len(biases)))
    ]

    new_model = eqx.tree_at(get_weights, model, new_weights)
    new_model = eqx.tree_at(get_biases, model, new_biases)

    return new_model


model = eqx.nn.MLP(1, 1, 4, 3, jnn.tanh, key=jr.key(0))

print("1st layer bias before", model.layers[0].bias)
print("1st layer weights before", model.layers[0].weight)

weight_init_fn = jnn.initializers.xavier_uniform  # or whataver you want here
bias_init_fn = jnn.initializers.zeros


model = initialize_linear_layers(model, weight_init_fn, bias_init_fn, jr.key(0))

print("1st layer bias after", model.layers[0].bias)
print("1st layer weights after", model.layers[0].weight)
