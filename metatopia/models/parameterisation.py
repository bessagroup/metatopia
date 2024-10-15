import equinox as eqx
import jax
import jax.numpy as jnp

###############################################################################
# A generic design model - base model + filters
###############################################################################
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,
)


class HParams(eqx.Module):  # Hyperparameters
    beta: float
    beta_max: float
    beta_increment: float

def get_design_parameterisation(cfg):
    """
    Returns the mapping from decision variables to the design space.
    """
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)
    hoyer_filter = get_hoyer_filter()

    def design_parameterisation(input, sample, params, static, hparams):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho, sample)  # Volume preserving
        rho = hoyer_filter(rho, sample)  # Enforce volume
        
        return rho.reshape(domain_shape), hparams

    return design_parameterisation
