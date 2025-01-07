import equinox as eqx
import jax.numpy as jnp
import jax.random as jr


class FourierFeatures(eqx.Module):
    """Fourier feature mapping layer."""

    frequencies: jnp.ndarray
    scale: float = 1.0

    def __init__(
        self,
        in_features: int,
        fourier_features: int,
        scale: float = 1.0,
        *,
        key: jr.PRNGKey,
    ):
        self.frequencies = scale * jr.normal(
            key, (fourier_features, in_features)
        )
        self.scale = scale

    def __call__(self, x):
        projections = 2 * jnp.pi * (x @ self.frequencies.T)

        return jnp.concatenate(
            [jnp.sin(projections), jnp.cos(projections)], axis=-1
        )


class FourierMLP(eqx.Module):
    """MLP with Fourier feature embedding."""

    fourier_layer: FourierFeatures
    mlp: eqx.nn.MLP
    name: str = "FourierMLP"

    def __init__(
        self,
        in_features: int,
        fourier_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        fourier_scale: float = 1.0,
        *,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, 2)

        self.fourier_layer = FourierFeatures(
            in_features=in_features,
            fourier_features=fourier_features,
            scale=fourier_scale,
            key=keys[0],
        )

        self.mlp = eqx.nn.MLP(
            in_size=2 * fourier_features,
            out_size=out_features,
            width_size=hidden_features,
            depth=hidden_layers,
            key=keys[1],
        )

    def __call__(self, x):
        x = self.fourier_layer(x)
        return self.mlp(x)
