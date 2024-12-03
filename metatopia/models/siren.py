import math
from typing import List, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt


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
        key,
    ):

        self.omega_0 = omega_0

        self.is_first = is_first
        self.in_features = in_features

        self.linear = eqx.nn.Linear(in_features, out_features, bias, key=key)

    def __call__(self, x):
        return jnp.sin(self.omega_0 * self.linear(x))


###############################################################################
class ModulatedSineLayer(eqx.Module):
    """
    Sine layer with a trainable shift parameter.
    """

    linear: eqx.nn.Linear
    shift: jax.Array
    omega_0: float
    is_first: bool

    def __init__(
        self,
        in_features: int,
        out_features: int,
        is_first: bool,
        omega_0: float,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = eqx.nn.Linear(in_features, out_features, key=key)
        self.shift = jnp.zeros((out_features,))

    def __call__(self, x):
        x = self.linear(x)
        return jnp.sin(self.omega_0 * (x + self.shift))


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
        key: jr.PRNGKey,
    ):

        self.omega_0 = omega_0

        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        # First layer
        keys = jr.split(key, hidden_layers + 2)

        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        if embedding_dim is not None:
            self.context_params = jnp.zeros(shape=(embedding_dim,))
        else:
            self.context_params = None

        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        self.layers = []

        input_layer = SineLayer(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            key=keys[0],
        )

        self.layers.append(input_layer)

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
            final_layer = eqx.nn.Linear(
                hidden_features, out_features, key=keys[-1]
            )
        else:
            final_layer = SineLayer(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                key=keys[-1],
            )

        self.layers.append(final_layer)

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
class SirenResidual(eqx.Module):
    """
    Siren with residual connections.
    """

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
        key: jr.PRNGKey,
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

        x = self.first_layer(x)

        for block in self.resnet_blocks:
            residual = x
            for layer in block:
                x = layer(x)

            x = 0.5 * (x + residual)

        x = self.output_layer(x)

        return x


###############################################################################
# Functa
###############################################################################
class ModulatedSiren(eqx.Module):
    layers: List
    omega_0: float
    shifts: List[jax.Array]

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        outermost_linear: bool = False,
        omega_0: float = 30.0,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = omega_0
        keys = jr.split(key, hidden_layers + 2)

        self.layers = []

        # First layer
        input_layer = ModulatedSineLayer(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            key=keys[0],
        )
        self.layers.append(input_layer)

        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(
                ModulatedSineLayer(
                    hidden_features,
                    hidden_features,
                    is_first=False,
                    omega_0=omega_0,
                    key=keys[i + 1],
                )
            )

        # Final layer
        if outermost_linear:
            final_layer = eqx.nn.Linear(
                hidden_features, out_features, key=keys[-1]
            )
        else:
            final_layer = ModulatedSineLayer(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                key=keys[-1],
            )
        self.layers.append(final_layer)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            jax.debug.print("Layer {x}", x=layer)
        return x


###############################################################################
def is_modulated_sine(x):
    return isinstance(x, ModulatedSineLayer)


def get_shifts(model):
    leaves = jt.leaves(model, is_leaf=is_modulated_sine)
    return [x.shift for x in leaves if is_modulated_sine(x)]


class LatentModulatedSiren(eqx.Module):
    layers: List
    omega_0: float
    latent_vector: jax.Array
    shift_mapping: eqx.Module
    total_shifts: int

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        latent_dim: int,
        outermost_linear: bool = False,
        omega_0: float = 30.0,
        *,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, hidden_layers + 3)  # + 1 for the shift mapping
        self.latent_vector = jnp.zeros((latent_dim,))

        self.omega_0 = omega_0

        self.total_shifts = hidden_layers + 1
        if not outermost_linear:
            self.total_shifts += 1

        self.shift_mapping = eqx.nn.MLP(
            in_size=latent_dim,
            out_size=hidden_features * self.total_shifts,
            width_size=hidden_features,
            depth=1,
            key=keys[0],
            activation=lambda x: x,
        )

        self.layers = []
        # First layer
        input_layer = ModulatedSineLayer(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            key=keys[1],
        )

        self.layers.append(input_layer)

        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(
                ModulatedSineLayer(
                    hidden_features,
                    hidden_features,
                    is_first=False,
                    omega_0=omega_0,
                    key=keys[i + 2],
                )
            )

        # Final layer
        if outermost_linear:
            final_layer = eqx.nn.Linear(
                hidden_features, out_features, key=keys[-1]
            )
            self.layers.append(final_layer)
        else:
            final_layer = ModulatedSineLayer(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                key=keys[-1],
            )
            self.layers.append(final_layer)
            self.shift_mapping_weights.append(
                jnp.zeros((out_features, latent_dim))
            )
            self.shift_mapping_biases.append(jnp.zeros(out_features))

    def compute_shift_modulation(self, latent_vector):
        all_shifts = self.shift_mapping(latent_vector)
        shifts = jnp.split(all_shifts, self.total_shifts)
        return list(shifts)

    def __call__(self, x):
        # Compute shifts from latent vector
        shifts = self.compute_shift_modulation(self.latent_vector)

        # Update shifts in ModulatedSineLayers
        model = eqx.tree_at(get_shifts, self, shifts)

        # Forward pass
        for layer in model.layers:
            x = layer(x)
        return x


###############################################################################
# Siren initialization utils
###############################################################################
def get_siren_weight_init_fn(omega_0: float):
    # [Note]: There is no need for a custom initialisation for the biases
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

    # Biases are correctly initialised by default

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
    type: Literal["standard", "modulated", "latent_modulated"],
    latent_dim: int = 0,
    *,
    key: jr.PRNGKey,
):

    if type == "standard":
        model = Siren(
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=out_features,
            outermost_linear=outermost_linear,
            omega_0=omega_0,
            key=key,
        )
    elif type == "modulated":
        model = ModulatedSiren(
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=out_features,
            outermost_linear=outermost_linear,
            omega_0=omega_0,
            key=key,
        )

    elif type == "latent_modulated":
        if latent_dim == 0:
            raise ValueError(
                "Latent dimension must be greater than 0 for latent modulated Siren."
            )

        model = LatentModulatedSiren(
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=out_features,
            latent_dim=latent_dim,
            outermost_linear=outermost_linear,
            omega_0=omega_0,
            key=key,
        )
    else:
        raise ValueError(f"Unknown Siren type: {type}")

    # NOTE: This will return the initialized model
    return init_siren(model, key=key)


def get_siren_residual_model(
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
    key: jr.PRNGKey,
):

    # Split the key
    model = SirenResidual(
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

    return init_siren(model, key=key)
