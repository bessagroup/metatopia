from functools import partial
import jax
import jax.numpy as jnp
#import numpy as onp
#import jax.scipy as jsp
import optimistix as optx


def get_filters(args):
    # Note [Igor]: This would be a great palce for all asserts/ checks
    # because it is outside of the jitted fns
    target_vf = args['volfrac']
    radius = args['rmin']
    mask = args['mask']
    design_shape = (args['nely'], args['nelx'])

    try:
        mask = jnp.broadcast_to(args['mask'], design_shape) > 0
    except ValueError:
        print("Mask shape must be broadcastable to the design shape")

    #  Broadcast the mask to the design shape
    assert mask.shape == design_shape, "Mask shape must match design shape"

    hoyer_filter_fn = partial(hoyer_volume_enforcing_filter,
                              target_vf=target_vf,
                              mask=mask)
    # cone_filter_fn = partial(cone_density_filter,
    #                          design_shape=design_shape,
    #                          radius=radius,
    #                          mask=mask)
    return hoyer_filter_fn


def apply_mask(design: jax.Array, mask: jax.Array = None):
    """Logic for design masking.

    Parameters
    ----------
    design : _type_
        _description_
    mask : _type_
        _description_
    """
    # NOTE [Igor]: For now, I am trying to avoid asserts to keep the code
    # functionally pure. Later on, I will use checkify where necessary.

    if mask is not None:
        return jnp.where(mask, design, 0.0)
    else:
        return design


def hoyer_volume_enforcing_filter(
    design: jax.Array,
    target_vf: float,
    mask: jax.Array,
) -> jax.Array:
    """Volume enforcing filter from "Neural reparameterization
    improves structural optimization" by Hoyer et al. See:
    https://arxiv.org/abs/1909.04240.

    The filter is applied to the design array in-place and projects the
    input design to a design that meets the target volume fraction.

    Parameters
    ----------
    design : jax.Array
        Input design.
    target_vf : float
        Target volume fraction to enforce on the design.

    Returns
    -------
    jax.Array
        Filtered design.
    """
    # # Ensure that the target volume fraction is between 0 and 1
    # assert (target_vf > 0.0
    #         and target_vf <= 1.0), "Volume fraction should be between 0 and 1"

    # NOTE: Heuristic bounds seem to perform very well here but should
    # be investigated further

    def logit(p):
        p = jnp.clip(p, 0, 1)
        return jnp.log(p) - jnp.log(1.0 - p)

    b1 = logit(target_vf) - jnp.max(design)
    b2 = logit(target_vf) - jnp.min(design)

    bounds = jnp.asarray([b1, b2])
    lb, ub = jnp.min(bounds), jnp.max(bounds)

    # NOTE [Igor]: Heuristic bounds worked very well for me here
    # TODO [Igor]: Need to handle masking better

    lb = -100.0
    ub = 100.0

    def transform_design(design, b):
        # Sigmoidal transform
        transformed = jax.nn.sigmoid(design + b)
        return transformed

    def volume_violation_fn(y, args):
        loss = transform_design(args, y).mean() - target_vf
        return loss

    bisection = optx.Bisection(atol=1e-5,
                               rtol=1e-5)

    b = optx.root_find(fn=volume_violation_fn,
                       solver=bisection,
                       y0=ub,
                       args=design,
                       options=dict(lower=lb, upper=ub),
                       max_steps=64,
                       throw=False,
                       )

    return transform_design(design, b.value)



import jax
import jax.numpy as jnp
import equinox as eqx

from typing import List
import math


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
                 key=jax.random.PRNGKey(0)):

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
                 key=jax.random.PRNGKey(0)):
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
        keys = jax.random.split(key, hidden_layers + 2)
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