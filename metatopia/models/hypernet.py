from functools import partial
from typing import List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import numpy as np


###############################################################################
# Hypernetwork for use with CAVIA
###############################################################################

# Good reference used for the implementation:
# https://github.com/cmt-dtu-energy/hypermagnetics


def is_linear(x):
    return isinstance(x, eqx.nn.Linear)


def get_weights(model):
    leaves = jt.leaves(model, is_leaf=is_linear)
    return [x.weight for x in leaves if is_linear(x)]


def get_biases(model):
    leaves = jt.leaves(model, is_leaf=is_linear)
    return [x.bias for x in leaves if is_linear(x)]


class HyperMLP(eqx.Module):
    """
    A hypernetwork which generates the weights for a target model using a simple
    MLP model.
    """

    target_net: eqx.Module
    hyper_net: eqx.nn.MLP
    context_params: jax.Array

    weight_sizes: List[int] = eqx.field(static=True)
    bias_sizes: List[int] = eqx.field(static=True)

    weight_shapes: List[Tuple[int, ...]] = eqx.field(static=True)
    bias_shapes: List[Tuple[int, ...]] = eqx.field(static=True)

    n_weights: int = eqx.field(static=True)
    n_biases: int = eqx.field(static=True)

    def __init__(
        self,
        target_net: eqx.Module,
        hyper_mlp_width: int,
        hyper_mlp_depth: int,
        embedding_dim: int,
        *,
        key: jr.PRNGKey,
    ):
        # Initialize context params to zero
        self.context_params = jnp.zeros(shape=(embedding_dim,))
        self.target_net = target_net

        # Precompute parameter shapes and sizes
        self.weight_shapes = [w.shape for w in get_weights(self.target_net)]
        self.bias_shapes = [b.shape for b in get_biases(self.target_net)]

        self.weight_sizes = [np.prod(s) for s in self.weight_shapes]
        self.bias_sizes = [np.prod(s) for s in self.bias_shapes]

        self.n_weights = sum(self.weight_sizes)
        self.n_biases = sum(self.bias_sizes)

        self.hyper_net = eqx.nn.MLP(
            in_size=embedding_dim,
            out_size=self.n_weights + self.n_biases,
            width_size=hyper_mlp_width,
            depth=hyper_mlp_depth,
            key=key,
        )

    def split_params(self, params, param_sizes):
        split_idx = np.cumsum(np.array(param_sizes)[:-1])
        return jnp.split(params, split_idx)

    def inject_params(self, target_net, flat_params):
        weights, biases = jnp.split(flat_params, [self.n_weights])
        # Reshape the weights and biases
        weights = self.split_params(weights, self.weight_sizes)
        biases = self.split_params(biases, self.bias_sizes)

        weights = [w.reshape(s) for w, s in zip(weights, self.weight_shapes)]
        biases = [b.reshape(s) for b, s in zip(biases, self.bias_shapes)]

        # Perform surgery on the target network
        new_target_net = eqx.tree_at(get_weights, target_net, weights)
        new_target_net = eqx.tree_at(get_biases, target_net, biases)

        return new_target_net

    def __call__(self, x, *, z=None):
        # Generate a flat array of params
        if z is None:
            flat_params = self.hyper_net(self.context_params).ravel()
        else:
            flat_params = self.hyper_net(z).ravel()
        target_net = self.inject_params(self.target_net, flat_params)

        return target_net(x)


###############################################################################
# Hypernetwork initialization utils
###############################################################################
# This initialisation follows the SIREN paper - Kaiming initialisation with the
# final layer weights scaled by 1e-2, and initialising the biases in the range
# of [-1/n, 1/n], where n is the number of inputs to the layer of the predicted
# SIREN


###############################################################################
def sitzmann_hyper_weight_init(weight, *, key):
    out, in_ = weight.shape
    gain = jnp.sqrt(2.0)
    std = gain / jnp.sqrt(in_)
    return (
        jax.random.normal(key, shape=weight.shape, dtype=weight.dtype)
        * std
        * 1e-2
    )


def sitzmann_hyper_bias_init(bias, in_features_target_net, *, key):
    bound = 1 / in_features_target_net
    return jax.random.uniform(
        key,
        shape=bias.shape,
        dtype=bias.dtype,
        minval=-bound,
        maxval=bound,
    )


###############################################################################
def hypernet_init(
    model,
    in_features_target_net,
    *,
    key,
):
    # Note that we only initialize the weights of the final layer!!
    is_linear = lambda x: isinstance(x, eqx.nn.Linear)

    get_weights = lambda m: [
        x.weight
        for x in jt.leaves(m.hyper_net.layers[-1], is_leaf=is_linear)
        if is_linear(x)
    ]
    get_biases = lambda m: [
        x.bias
        for x in jt.leaves(m.hyper_net.layers[-1], is_leaf=is_linear)
        if is_linear(x)
    ]

    weights = get_weights(model)
    biases = get_biases(model)

    wkey, bkey = jr.split(key)
    wkeys, bkeys = jr.split(wkey, len(weights)), jr.split(bkey, len(biases))

    weight_init_fn = sitzmann_hyper_weight_init
    bias_init_fn = sitzmann_hyper_bias_init

    new_weights = [
        weight_init_fn(weight, key=subkey)
        for weight, subkey in zip(weights, wkeys)
    ]

    bias_init = partial(
        bias_init_fn, in_features_target_net=in_features_target_net
    )

    new_biases = [
        bias_init(bias, key=subkey) for bias, subkey in zip(biases, bkeys)
    ]

    init_model = eqx.tree_at(get_weights, model, new_weights)
    init_model = eqx.tree_at(get_biases, init_model, new_biases)

    return init_model


def get_hypernet_model(
    target_net: eqx.Module,
    hyper_mlp_width: int,
    hyper_mlp_depth: int,
    embedding_dim: int,
    in_features_target_net: int,
    *,
    key: jr.PRNGKey,
) -> HyperMLP:

    model_key, init_key = jr.split(key)

    model = HyperMLP(
        target_net=target_net,
        hyper_mlp_depth=hyper_mlp_depth,
        hyper_mlp_width=hyper_mlp_width,
        embedding_dim=embedding_dim,
        key=model_key,
    )

    initialised_model = hypernet_init(
        model, in_features_target_net=in_features_target_net, key=init_key
    )

    return initialised_model
