import math
from functools import reduce
from typing import Callable, List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


###############################################################################
# Sine layer definition with custom init
###############################################################################
class SineLayer(eqx.Module):
    omega_0: float
    is_first: bool
    in_features: int
    linear: eqx.nn.Linear

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        is_first=False,
        omega_0: float = 30.0,
        *,
        key
    ):

        self.omega_0 = omega_0

        self.is_first = is_first
        self.in_features = in_features

        self.linear = eqx.nn.Linear(in_features, out_features, bias, key=key)

    def __call__(self, x):
        return jnp.sin(self.omega_0 * self.linear(x))


###############################################################################
# Siren definition
###############################################################################
class Siren(eqx.Module):
    layers: List
    omega_0: float

    # Context
    concatenate_context: bool
    embedding_dim: int
    context_params: jax.Array

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        outermost_linear: bool = False,
        omega_0: float = 30.0,
        concatenate_context: bool = False,
        embedding_dim: int | None = None,
        *,
        key: jr.PRNGKey
    ):

        self.omega_0 = omega_0
        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        self.context_params = jnp.zeros(shape=(embedding_dim,))

        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        # First layer
        keys = jr.split(key, hidden_layers + 2)
        self.layers = []
        self.layers.append(
            SineLayer(
                in_features,
                hidden_features,
                is_first=True,
                omega_0=omega_0,
                key=keys[0],
            )
        )

        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(
                SineLayer(
                    hidden_features,
                    hidden_features,
                    is_first=False,
                    omega_0=omega_0,
                    key=keys[i + 1],
                )
            )

        if outermost_linear:
            final_linear = eqx.nn.Linear(
                hidden_features, out_features, key=keys[-1]
            )
            self.layers.append(final_linear)
        else:
            self.layers.append(
                SineLayer(
                    hidden_features,
                    out_features,
                    is_first=False,
                    omega_0=omega_0,
                    key=keys[-1],
                )
            )

    def __call__(self, x):
        if self.concatenate_context and self.embedding_dim is not None:
            x = jnp.concatenate(
                (x, jnp.resize(self.context_params, (self.embedding_dim,))),
                axis=-1,
            )

        for layer in self.layers[:-1]:
            x = layer(x)  # Note: Activations are already included
        return self.layers[-1](x)


########################################################################
class NeuralImplicitFlow(eqx.Module):
    omega_0: float
    first_layer: SineLayer
    resnet_blocks: List[List[SineLayer]]
    output_layer: eqx.Module

    # Context
    concatenate_context: bool
    embedding_dim: int
    context_params: jax.Array

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        outermost_linear: bool = False,
        num_resnet_blocks: int = 2,
        num_layers_per_block: int = 2,
        omega_0: float = 30.0,
        concatenate_context: bool = False,
        embedding_dim: int | None = None,
        *,
        key: jr.PRNGKey
    ):

        # Store the input values
        self.omega_0 = omega_0

        # Split the keys for initialisation
        num_layers = num_resnet_blocks * num_layers_per_block + 2
        keys = jr.split(key, num_layers)

        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        if embedding_dim is not None:
            self.context_params = jnp.zeros(shape=(embedding_dim,))
        else:
            self.context_params = None

        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        # First layer
        self.first_layer = SineLayer(
            in_features=in_features,
            out_features=hidden_features,
            is_first=True,
            omega_0=omega_0,
            key=keys[0],
        )
        self.resnet_blocks = []

        for i in range(num_resnet_blocks):
            block_layers = [
                SineLayer(
                    in_features=hidden_features,
                    out_features=hidden_features,
                    is_first=False,
                    omega_0=omega_0,
                    key=keys[i * num_layers_per_block + j + 1],
                )
                for j in range(num_layers_per_block)
            ]
            self.resnet_blocks.append(block_layers)

        if outermost_linear:
            self.output_layer = eqx.nn.Linear(
                in_features=hidden_features,
                out_features=out_features,
                key=keys[-1],
            )
        else:
            self.output_layer = SineLayer(
                in_features=hidden_features,
                out_features=out_features,
                is_first=False,
                omega_0=omega_0,
                key=keys[-1],
            )

    def __call__(self, x):

        if self.concatenate_context and self.embedding_dim is not None:

            x = jnp.concatenate(
                (x, jnp.resize(self.context_params, (self.embedding_dim,))),
                axis=-1,
            )

            # For SIREN, we clip the input to [-1, 1]
            x = jnp.clip(x, -1.0, 1.0)

        x = self.first_layer(x)

        for block in self.resnet_blocks:
            residual = x
            for layer in block:
                x = layer(x)

            x = 0.5 * (x + residual)

        x = self.output_layer(x)

        return x


###############################################################################
class MLPContext(eqx.Module):

    mlp: eqx.Module
    concatenate_context: bool
    embedding_dim: int
    context_params: jax.Array

    @property
    def layers(self):
        return self.mlp.layers

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        concatenate_context: bool = False,
        embedding_dim: int | None = None,
        *,
        key: jr.PRNGKey
    ):

        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        self.context_params = jnp.zeros(shape=(embedding_dim,))

        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        self.mlp = eqx.nn.MLP(
            in_size=in_features,
            out_size=out_features,
            width_size=hidden_features,
            depth=hidden_layers,
            key=key,
        )

    def __call__(self, x):
        if self.concatenate_context and self.embedding_dim is not None:
            x = jnp.concatenate(
                (x, jnp.resize(self.context_params, (self.embedding_dim,))),
                axis=-1,
            )

        return self.mlp(x)
    

class MLPContextHypernet(eqx.Module):

    mlp: eqx.Module
    embedding_dim: int
    context_params: jax.Array

    @property
    def layers(self):
        return self.mlp.layers

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        concatenate_context: bool = False,
        embedding_dim: int | None = None,
        *,
        key: jr.PRNGKey
    ):

        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        self.context_params = jnp.zeros(shape=(embedding_dim,))

        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        self.mlp = eqx.nn.MLP(
            in_size=in_features,
            out_size=out_features,
            width_size=hidden_features,
            depth=hidden_layers,
            key=key,
        )

    def __call__(self, x):
        if self.concatenate_context and self.embedding_dim is not None:
            x = jnp.concatenate()

        return self.mlp(x)


###############################################################################
# Siren initialization utils
###############################################################################
def get_siren_weight_init_fn(omega_0: float):
    # Note that there is no need for a custom initialisation for the biases
    # becasue the default initialisation in Equinox is Glorot uniform

    def siren_weight_init(
        weight: jax.Array,
        key: jr.PRNGKey,
        is_first: bool,
    ):
        out, in_ = weight.shape

        if is_first:
            lim = 1.0 / in_
        else:
            lim = math.sqrt(6.0 / in_) / omega_0

        return jax.random.uniform(
            key, (out, in_), weight.dtype, minval=-lim, maxval=lim
        )

    return siren_weight_init


def init_siren(model: Siren, *, key):
    is_linear = lambda x: isinstance(x, eqx.nn.Linear)
    get_weights = lambda m: [
        x.weight
        for x in jax.tree_util.tree_leaves(m, is_leaf=is_linear)
        if is_linear(x)
    ]

    weights = get_weights(model)

    siren_weight_init = get_siren_weight_init_fn(model.omega_0)
    is_firsts = [True] + [False] * (len(weights) - 1)

    wkeys = jr.split(key, len(weights))

    new_weights = [
        siren_weight_init(weight, subkey, is_first)
        for weight, subkey, is_first in zip(weights, wkeys, is_firsts)
    ]

    init_model = eqx.tree_at(get_weights, model, new_weights)
    return init_model


###############################################################################
# Function to get initialised models
###############################################################################
def get_siren_model(
    in_features: int,
    hidden_features: int,
    hidden_layers: int,
    out_features: int,
    outermost_linear: bool,
    omega_0: float,
    *,
    key: jr.PRNGKey
):
    # Split the key
    model = Siren(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        outermost_linear=outermost_linear,
        omega_0=omega_0,
        key=key,
    )

    # NOTE: This will return the initialized model
    return init_siren(model, key=key)


def get_nif_model(
    in_features: int,
    hidden_features: int,
    out_features: int,
    num_resnet_blocks: int,
    num_layers_per_block: int,
    outermost_linear: bool,
    omega_0: float,
    concatenate_context=False,
    embedding_dim=None,
    *,
    key: jr.PRNGKey
):

    # Split the key
    model = NeuralImplicitFlow(
        in_features=in_features,
        hidden_features=hidden_features,
        out_features=out_features,
        num_resnet_blocks=num_resnet_blocks,
        num_layers_per_block=num_layers_per_block,
        outermost_linear=outermost_linear,
        omega_0=omega_0,
        concatenate_context=concatenate_context,
        embedding_dim=embedding_dim,
        key=key,
    )

    # NOTE: This will return the initialized model
    return init_siren(model, key=key)


###############################################################################
# Simple MLP used in the sinusoidal regression tasks
###############################################################################
def get_simple_mlp_model(key: jr.PRNGKey):
    model = eqx.nn.MLP(
        in_size=1,
        out_size=1,
        width_size=40,
        depth=2,
        key=key,
    )
    return model


###############################################################################
# A generic design model - base model + filters
###############################################################################
class DesignModel(eqx.Module):
    base_model: eqx.Module
    domain_shape: Tuple[int, int]
    filters: List[Callable]
    boost_factor: jax.Array = jnp.array([5.0])

    @property
    def output_layer(self):
        return self.base_model.output_layer

    @property
    def context_params(self):
        return self.base_model.context_params

    def apply_filters(self, rho, sample):
        # Apply the filters in sequence
        return reduce(lambda r, f: f(r, sample), self.filters, rho)

    def __call__(self, input, sample):
        rho = jax.vmap(self.base_model)(input)

        rho_boosted = rho * self.boost_factor
        filtered = self.apply_filters(rho_boosted, sample)
        return filtered.reshape(self.domain_shape)
