import math
from typing import List

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from .siren import init_siren


class RealGaborLayer(eqx.Module):
    """Implicit representation with real Gabor nonlinearity."""

    omega_0: float
    scale_0: float
    is_first: bool
    in_features: int
    freq_scale: eqx.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        is_first: bool = False,
        omega_0: float = 10.0,
        scale_0: float = 40.0,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = omega_0
        self.scale_0 = scale_0
        self.is_first = is_first

        self.in_features = in_features

        # Like in GINN
        self.freq_scale = eqx.nn.Linear(
            in_features, 2 * out_features, bias, key=key
        )

    def __call__(self, x):
        # x = self.linear(x)
        omega, scale = jnp.split(self.freq_scale(x), 2, axis=-1)

        return jnp.cos(self.omega_0 * omega) * jnp.exp(
            -(self.scale_0 * scale**2)
        )


class ComplexGaborLayer(eqx.Module):
    """Implicit representation with complex Gabor nonlinearity."""

    omega_0: float
    scale_0: float
    is_first: bool
    in_features: int
    linear: eqx.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        is_first: bool = False,
        omega_0: float = 10.0,
        scale_0: float = 40.0,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = omega_0
        self.scale_0 = scale_0
        self.is_first = is_first

        self.in_features = in_features

        dtype = jnp.float64 if is_first else jnp.complex128

        self.linear = eqx.nn.Linear(
            in_features, out_features, bias, key=key, dtype=dtype
        )

    def __call__(self, x):
        lin = self.linear(x)
        print("Lin:", lin.dtype)

        omega = self.omega_0 * lin
        scale = self.scale_0 * lin

        result = jnp.exp(1j * omega - jnp.square(jnp.abs(scale)))

        print("Result:", result.dtype)

        return result


class WIRE(eqx.Module):
    """Wavelet Implicit Neural Representation with context support."""

    layers: List
    omega_0: float
    scale: float

    # Context parameters
    concatenate_context: bool
    embedding_dim: int
    context_params: jax.Array

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        outermost_linear: bool = True,
        omega_0: float = 30.0,
        scale: float = 10.0,
        complex_activation: bool = True,
        concatenate_context: bool = False,
        embedding_dim: int | None = None,
        *,
        key: jr.PRNGKey,
    ):
        self.omega_0 = jnp.array(omega_0)
        self.scale = jnp.array(scale)

        # Context parameters
        self.concatenate_context = concatenate_context
        self.embedding_dim = embedding_dim

        if embedding_dim is not None:
            self.context_params = jnp.zeros(shape=(embedding_dim,))
        else:
            self.context_params = None

        # Adjust input features if using context
        if concatenate_context and embedding_dim is not None:
            in_features += embedding_dim

        # Adjust hidden features for complex numbers
        hidden_features = int(hidden_features / math.sqrt(2))

        # Split keys for initialization
        keys = jr.split(key, hidden_layers + 2)

        # Build network
        self.layers = []

        if complex_activation:
            wavelet = ComplexGaborLayer
        else:
            wavelet = RealGaborLayer

        # First layer
        input_layer = wavelet(
            in_features,
            hidden_features,
            is_first=True,
            omega_0=omega_0,
            scale_0=scale,
            key=keys[0],
        )
        self.layers.append(input_layer)

        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(
                wavelet(
                    hidden_features,
                    hidden_features,
                    is_first=False,
                    omega_0=omega_0,
                    scale_0=scale,
                    key=keys[i + 1],
                )
            )

        # Output layer
        if outermost_linear:
            final_layer = eqx.nn.Linear(
                hidden_features,
                out_features,
                dtype=jnp.complex128 if complex_activation else jnp.float64,
                key=keys[-1],
            )
        else:
            final_layer = wavelet(
                hidden_features,
                out_features,
                is_first=False,
                omega_0=omega_0,
                scale_0=scale,
                key=keys[-1],
            )

        self.layers.append(final_layer)

    def __call__(self, x):
        # Concatenate context if available
        if self.concatenate_context and self.embedding_dim is not None:
            x = jnp.concatenate(
                (x, jnp.resize(self.context_params, (self.embedding_dim,))),
                axis=-1,
            )

        # Forward pass through layers
        for layer in self.layers:
            x = layer(x)

        # Return real component of output
        return jnp.real(x)


def get_wire_model(
    in_features: int,
    hidden_features: int,
    hidden_layers: int,
    out_features: int,
    outermost_linear: bool = True,
    omega_0: float = 30.0,
    scale: float = 10.0,
    complex_activation: bool = True,
    concatenate_context: bool = False,
    embedding_dim: int | None = None,
    *,
    key: jr.PRNGKey,
):
    """Helper function to create and initialize a WIRE model."""

    wire = WIRE(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        outermost_linear=outermost_linear,
        omega_0=omega_0,
        scale=scale,
        complex_activation=complex_activation,
        concatenate_context=concatenate_context,
        embedding_dim=embedding_dim,
        key=key,
    )

    return wire
    return init_siren(wire, key=key)
