from functools import partial
import jax
import jax.numpy as jnp
#import numpy as onp
#import jax.scipy as jsp
import optimistix as optx


def get_hoyer_filter(cfg):
    # Adjusts the filter to the TopOptConfig
    hoyer_filter_fn = partial(hoyer_volume_enforcing_filter,
                              target_vf=cfg.target_vf)
    return hoyer_filter_fn


def hoyer_volume_enforcing_filter(
    design: jax.Array,
    target_vf: float,
) -> jax.Array:
    
    """Volume enforcing filter from "Neural reparameterization
    improves structural optimization" by Hoyer et al. See:
    https://arxiv.org/abs/1909.04240.

    The filter is applied to the design array in-place and projects the
    input design to a design that meets the target volume fraction.

    Parameters
    ----------
    design : jax.Array
        Input design (density field).
    target_vf : float
        Target volume fraction to enforce on the design.

    Returns
    -------
    jax.Array
        Filtered design.
    """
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

    lb = -1000.0
    ub = 1000.0

    def transform_design(design, b):
        # Sigmoidal transform
        transformed = jax.nn.sigmoid(design + b)
        return transformed

    def volume_violation_fn(y, args):
        loss = transform_design(args, y).mean() - target_vf
        return loss

    bisection = optx.Bisection(atol=1e-5, rtol=1e-5)

    b = optx.root_find(
        fn=volume_violation_fn,
        solver=bisection,
        y0=ub,
        args=design,
        options=dict(lower=lb, upper=ub),
        max_steps=64,
        throw=False,
    )

    return transform_design(design, b.value)
