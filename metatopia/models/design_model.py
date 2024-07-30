from functools import reduce
from typing import Callable, List, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp


###############################################################################
# A generic design model - base model + filters
###############################################################################
class DesignModel(eqx.Module):
    base_model: eqx.Module
    domain_shape: Tuple[int, int]
    filters: List[Callable]
    boost_factor: jax.Array = jnp.array([5.0])

    @property
    def output_layer(self):
        return self.base_model.output_layer

    @property
    def context_params(self):
        return self.base_model.context_params

    def apply_filters(self, rho, sample, hyperparams):
        # Apply the filters in sequence
        return reduce(
            lambda r, f: f(r, sample, hyperparams), self.filters, rho
        )

    def __call__(self, input, sample, hyperparams=None):
        rho = jax.vmap(self.base_model)(input)
        rho_boosted = rho * self.boost_factor
        filtered = self.apply_filters(rho_boosted, sample, hyperparams)
        return filtered.reshape(self.domain_shape)
