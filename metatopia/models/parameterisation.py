from functools import reduce
from typing import Callable, List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

###############################################################################
# A generic design model - base model + filters
###############################################################################
import metatopia as mtp
from metatopia.filters import get_cone_filter, get_hoyer_filter


def get_design_parameterisation(cfg):
    """
    Returns the mapping from decision variables to the design space.
    """
    # model = mtp.models.get_model_by_name(cfg.base_model.name)(
    #     key=key, **cfg.base_model.hyperparameters
    # )
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)
    hoyer_filter = get_hoyer_filter()

    def design_function(input, sample, params, static):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho_boosted = rho * 10.0
        filtered = density_filter(rho_boosted, sample)
        filtered = hoyer_filter(filtered, sample)
        return filtered.reshape(domain_shape)

    return design_function


# class DesignModel(eqx.Module):
#     base_model: eqx.Module
#     filters: List[Callable]
#     boost_factor: jax.Array = jnp.array([5.0])

#     @property
#     def output_layer(self):
#         return self.base_model.output_layer

#     @property
#     def context_params(self):
#         return self.base_model.context_params

#     def apply_filters(self, rho, sample):
#         # Apply the filters in sequence
#         return reduce(
#             lambda r, f: f(r, sample), self.filters, rho
#         )

#     def __call__(self, input, sample):
#         rho = jax.vmap(self.base_model)(input)
#         rho_boosted = rho * self.boost_factor
#         filtered = self.apply_filters(rho_boosted, sample)
#         normals_shape = sample["normals"].shape
#         domain_shape = (normals_shape[0] - 1, normals_shape[1] - 1)

#         return filtered.reshape(domain_shape)
