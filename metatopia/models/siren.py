import math
from typing import List, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt


###############################################################################
# Custom initialization utils
###############################################################################
def siren_weight_init(
    weight: jax.Array,
    omega_0: float,
    is_first: bool,
    *,
    key: jr.PRNGKey,
):
    f_out, f_in = weight.shape

    if is_first:
        lim = 1.0 / f_in
    else:
        lim = math.sqrt(6.0 / f_in) / omega_0

    return jr.uniform(
        key, (f_out, f_in), weight.dtype, minval=-lim, maxval=lim
    )


def init_siren_weights(
    linear: eqx.nn.Linear, omega_0: float, is_first: bool, *, key: jr.PRNGKey
):
    get_weights = lambda x: x.weight
    weights = get_weights(linear)
    new_weight = siren_weight_init(weights, omega_0, is_first, key=key)

    return eqx.tree_at(get_weights, linear, new_weight)


###############################################################################
# Standard sine layer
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

        linear = eqx.nn.Linear(in_features, out_features, bias, key=key)
        self.linear = init_siren_weights(linear, omega_0, is_first, key=key)

    def __call__(self, x):
        return jnp.sin(self.omega_0 * self.linear(x))


###############################################################################
# Sine layer with FilM modulation
###############################################################################
class FiLM(eqx.Module):
    """
    Feature-wise linear modulation from Perez et al. (2018).
    """

    scale: jax.Array | float
    shift: jax.Array | float

    def __call__(self, x):
        return x * self.scale + self.shift


class ModulatedSineLayer(eqx.Module):
    """
    Sine layer with FiLM modulations, as introduced in Pi-GAN
    """

    linear: eqx.nn.Linear
    film: FiLM
    omega_0: float
    is_first: bool
    modulate_scale: bool = True
    modulate_shift: bool = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        is_first: bool,
        omega_0: float,
        modulate_scale: bool = True,
        modulate_shift: bool = True,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = omega_0
        self.modulate_scale = modulate_scale
        self.modulate_shift = modulate_shift
        self.is_first = is_first

        linear = eqx.nn.Linear(in_features, out_features, key=key)
        self.linear = init_siren_weights(linear, omega_0, is_first, key=key)

        scale = jnp.ones((out_features,)) if modulate_scale else 1.0
        shift = jnp.zeros((out_features,)) if modulate_shift else 0.0

        self.film = FiLM(scale=scale, shift=shift)

    def __call__(self, x):
        x = self.linear(x)
        x = self.film(x)
        return jnp.sin(self.omega_0 * x)


###############################################################################
# Siren and friends
###############################################################################
class Siren(eqx.Module):
    layers: List
    name: str = "Siren"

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

        # First layer
        keys = jr.split(key, hidden_layers + 2)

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
            # [NOTE] LInear layers require explicit initialization
            final_layer = init_siren_weights(
                final_layer, omega_0=omega_0, is_first=False, key=keys[-1]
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
        for layer in self.layers[:-1]:
            x = layer(x)
        return self.layers[-1](x)


###############################################################################
class ResidualSiren(eqx.Module):
    """
    Siren with residual connections.
    """

    first_layer: SineLayer
    resnet_blocks: List[List[SineLayer]]
    output_layer: eqx.Module
    name: str = "ResidualSiren"

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        outermost_linear: bool = False,
        num_resnet_blocks: int = 2,
        num_layers_per_block: int = 2,
        omega_0: float = 30.0,
        *,
        key: jr.PRNGKey,
    ):

        # Split the keys for initialisation
        num_layers = num_resnet_blocks * num_layers_per_block + 2
        keys = jr.split(key, num_layers)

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
            output_layer = eqx.nn.Linear(
                in_features=hidden_features,
                out_features=out_features,
                key=keys[-1],
            )

            self.output_layer = init_siren_weights(
                output_layer, omega_0, False, key=keys[-1]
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
###############################################################################
class ModulatedSiren(eqx.Module):
    layers: List
    name: str = "ModulatedSiren"

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        outermost_linear: bool = False,
        omega_0: float = 30.0,
        modulate_scale: bool = True,
        modulate_shift: bool = True,
        *,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, hidden_layers + 2)

        self.layers = []

        # First layer
        input_layer = ModulatedSineLayer(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            modulate_scale=modulate_scale,
            modulate_shift=modulate_shift,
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
                    modulate_scale=modulate_scale,
                    modulate_shift=modulate_shift,
                    key=keys[i + 1],
                )
            )

        # Final layer
        if outermost_linear:
            final_layer = eqx.nn.Linear(
                hidden_features, out_features, key=keys[-1]
            )

            final_layer = init_siren_weights(
                final_layer, omega_0, False, key=keys[-1]
            )
        else:
            final_layer = ModulatedSineLayer(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                modulate_scale=False,
                modulate_shift=False,
                key=keys[-1],
            )
        self.layers.append(final_layer)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


###############################################################################
class LatentModulatedSiren(eqx.Module):
    layers: List
    latent_vector: jax.Array
    film_generator: eqx.Module
    modulate_scale: bool
    modulate_shift: bool
    n_film_layers: int
    n_film_params_per_layer: int
    name: str = "LatentModulatedSiren"

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        latent_dim: int,
        outermost_linear: bool = False,
        modulate_scale: bool = True,
        modulate_shift: bool = True,
        omega_0: float = 30.0,
        *,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, 3)  # FiLM generator, Sine network

        # Initialize latent vector
        self.latent_vector = jnp.zeros((latent_dim,))

        # At least one of the two should be True
        if not (modulate_scale or modulate_shift):
            raise ValueError(
                "At least one of modulate_scale or modulate_shift must be True"
            )
        self.modulate_scale = modulate_scale
        self.modulate_shift = modulate_shift

        # Calculate number of FiLM parameters
        n_film_layers = hidden_layers + 1  # +1 for the input layer
        n_film_params_per_layer = hidden_features * (
            int(modulate_scale) + int(modulate_shift)
        )

        self.n_film_layers = n_film_layers
        self.n_film_params_per_layer = n_film_params_per_layer

        self.film_generator = eqx.nn.Linear(
            in_features=latent_dim,
            out_features=n_film_layers * n_film_params_per_layer,
            key=keys[0],
        )

        self.layers = []
        layer_keys = jr.split(keys[1], hidden_layers + 2)

        # First layer
        input_layer = ModulatedSineLayer(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            modulate_scale=modulate_scale,
            modulate_shift=modulate_shift,
            key=layer_keys[0],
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
                    modulate_scale=modulate_scale,
                    modulate_shift=modulate_shift,
                    key=layer_keys[i + 1],
                )
            )

        # Final layer
        if outermost_linear:
            final_layer = eqx.nn.Linear(
                hidden_features, out_features, key=layer_keys[-1]
            )
            final_layer = init_siren_weights(
                final_layer, omega_0, False, key=keys[-1]
            )
        else:
            final_layer = ModulatedSineLayer(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                modulate_scale=False,
                modulate_shift=False,
                key=layer_keys[-1],
            )

        self.layers.append(final_layer)

    def compute_film_params(self, latent_vector):
        all_params = self.film_generator(latent_vector)
        all_params = all_params.reshape((self.n_film_layers, -1))

        def make_film_params(layer_params):
            if self.modulate_scale and self.modulate_shift:
                scale, shift = jnp.split(layer_params, 2)
                return FiLM(scale + 1.0, shift)
            elif self.modulate_scale:
                return FiLM(layer_params + 1.0, 0.0)
            elif self.modulate_shift:
                return FiLM(1.0, layer_params)

        return [make_film_params(p) for p in all_params]

    def __call__(self, x):
        # Compute shifts from latent vector
        film_params = self.compute_film_params(self.latent_vector)

        for param in film_params:
            if self.modulate_scale:
                print(
                    "Scale stats:", jnp.mean(param.scale), jnp.std(param.scale)
                )
            if self.modulate_shift:
                print(
                    "Shift stats:", jnp.mean(param.shift), jnp.std(param.shift)
                )

        # Update shifts in ModulatedSineLayers
        model = eqx.tree_at(
            lambda m: [l.film for l in m.layers[:-1]], self, film_params
        )

        # Forward pass
        for layer in model.layers:
            x = layer(x)
        return x
