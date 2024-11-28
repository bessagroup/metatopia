import equinox as eqx
import jax.random as jr
import jax.numpy as jnp
from metatopia.filters import get_cone_filter, get_hoyer_filter
from metatopia.models.siren import get_siren_residual_model
from metatopia.utils import get_grid_coords, load_tree

from metatopia.dataset.validation_problems import mbb_beam
from pathlib import Path

key = jr.PRNGKey(0)


model = get_siren_residual_model(
    in_features=3,
    hidden_features=256,
    out_features=1,
    omega_0=60.0,
    num_resnet_blocks=2,
    num_layers_per_block=2,
    outermost_linear=True,
    key=key,
)

domain_shape = (64, 64)
density_filter = get_cone_filter(domain_shape, r_min=2)
hoyer_filter = get_hoyer_filter()


def design_parameterisation(input, sample, params, static):
    model = eqx.combine(params, static)
    rho = eqx.filter_vmap(model)(input)
    rho *= 10.0  # Boost the signal prior to filtering
    rho = density_filter(rho, sample)  # Volume preserving
    rho = hoyer_filter(rho, sample)  # Enforce volume

    return rho.reshape(domain_shape)


sample = mbb_beam(64, 64, 0.3)
coords = get_grid_coords(domain_shape)

# NOTE: This should be replaced with actuaL strain energy values
dummy_strain_energy = jnp.ones(domain_shape)
dummy_strain_energy = dummy_strain_energy.reshape(-1, 1)
input = jnp.concatenate([coords, dummy_strain_energy], axis=1)




# Load the models
path = "experiments/model_for_g/model_weights"
init_model = load_tree(model, path, name="init_model")
learned_model = load_tree(model, path, name="learned_model")

import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 6))

plot_settings = dict(cmap="Greys", vmin=0, vmax=1)

for i, model in enumerate([init_model, learned_model]):
    params, static = eqx.partition(model, eqx.is_array)
    rho = design_parameterisation(input, sample, params, static)
    ax[i].imshow(rho, **plot_settings)

plt.show()  
