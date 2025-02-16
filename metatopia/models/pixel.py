import equinox as eqx
import jax.numpy as jnp


class PixelModel(eqx.Module):
    """For conventional TO, the model is a pixelated design.

    Note that the initial design is a uniform design 
    of ones.
    """
    params: jnp.ndarray
    name: str

    def __init__(self, design_shape, name="Pixel"):
        self.name = name
        # create trainable parameters
        self.params = jnp.ones(design_shape)

    def scale_init(self, scale):
        """Returns a new instance of the model with updated params."""
        return eqx.tree_at(lambda m: m.params, self, self.params * scale)

    def set_params(self, params):
        return eqx.tree_at(lambda m: m.params, self, params)

    def __call__(self, x=None):
        return self.params
