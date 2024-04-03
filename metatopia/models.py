import equinox as eqx
import jax.random as jr
import jax.numpy as jnp

from typing import List

# TODO: Add Siren's custom init
class SineLayer(eqx.Module):
    omega_0: float
    is_first: bool
    in_features: int
    linear: eqx.nn.Linear

    def __init__(self,
                 in_features,
                 out_features,
                 bias=True,
                 is_first=False,
                 omega_0=30.0,
                 key=jr.PRNGKey(0)):

        self.omega_0 = omega_0
        self.is_first = is_first

        self.in_features = in_features
        self.linear = eqx.nn.Linear(in_features, out_features, bias, key=key)

    def __call__(self, x):
        return jnp.sin(self.omega_0 * self.linear(x))


class Siren(eqx.Module):
    layers: List

    def __init__(self,
                 in_features,
                 hidden_features,
                 hidden_layers,
                 out_features,
                 outermost_linear=False,
                 omega_0=30.0,
                 key=jr.PRNGKey(0)):
        """_summary_

        Parameters
        ----------
        in_features : _type_
            _description_
        hidden_features : _type_
            _description_
        hidden_layers : _type_
            _description_
        out_features : _type_
            _description_
        outermost_linear : bool, optional
            _description_, by default False
        first_omega_0 : int, optional
            _description_, by default 30
        hidden_omega_0 : _type_, optional
            _description_, by default 30.
        """
        # First layer
        keys = jr.split(key, hidden_layers + 2)
        self.layers = []
        self.layers.append(
            SineLayer(in_features,
                      hidden_features,
                      is_first=True,
                      omega_0=omega_0,
                      key=keys[0]))

        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(
                SineLayer(hidden_features,
                          hidden_features,
                          is_first=False,
                          omega_0=omega_0,
                          key=keys[i + 1]))

        if outermost_linear:
            final_linear = eqx.nn.Linear(hidden_features,
                                         out_features,
                                         key=keys[-1])
            self.layers.append(final_linear)
        else:
            self.layers.append(
                SineLayer(hidden_features,
                          out_features,
                          is_first=False,
                          omega_0=omega_0,
                          key=keys[-1]))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = layer(x)  # Note: Activations are already included
        return self.layers[-1](x)

def create_simple_mlp_model(key: jr.PRNGKey = jr.PRNGKey(0)):
    model = eqx.nn.MLP(in_size=1,
                        out_size=1,
                        width_size=40,
                        depth=2,
                        key=key,)
    return model



