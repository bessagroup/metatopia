import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


class ContextMLP(eqx.Module):
    """
    MLP with optional conditioning on learnable context parameters. Used
    with CAVIA-like meta-learners.
    """

    mlp: eqx.Module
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
        context_features: int | None = 0,
        *,
        key: jr.PRNGKey
    ):

        self.context_params = jnp.zeros(shape=(context_features,))

        self.mlp = eqx.nn.MLP(
            in_size=in_features + context_features,
            out_size=out_features,
            width_size=hidden_features,
            depth=hidden_layers,
            key=key,
        )

    def __call__(self, x):
        x = jnp.concatenate(
            (x, jnp.resize(self.context_params, (self.context_features,))),
            axis=-1,
        )

        return self.mlp(x)
