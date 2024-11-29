import equinox as eqx
import jax
import jax.numpy as jnp


class LinearTestModel(eqx.Module):
    """
    Simple linear model for testing purposes.
    """
    inner_model: dict
    hyper_model: dict
    # weight: jax.Array
    # bias: jax.Array
    # h_params: dict

    def __init__(self, in_features: int, out_features: int,
                 key: jax.random.PRNGKey,
                 h_params: dict = None):
        weight = jax.random.normal(key, (in_features, out_features))
        bias = jnp.zeros((out_features,))
        self.inner_model = {'weight': weight, 'bias': bias}
        if h_params is None:
            h_params = {'lr': 1e-3, 'mask': jnp.ones((in_features, out_features))}
        else:
            h_params = {}
        self.hyper_model = h_params
    
    @property
    def weight(self):
        return self.inner_model['weight']
    
    @property
    def bias(self):
        return self.inner_model['bias']

    def __call__(self, x):
        return x @ self.weight + self.bias
    
