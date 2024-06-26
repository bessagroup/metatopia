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
