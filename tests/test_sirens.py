import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from metatopia.models import (
    LatentModulatedSiren,
    ModulatedSineLayer,
    SineLayer,
    Siren,
    siren_weight_init,
)


def test_siren_weight_init():
    key = jr.PRNGKey(0)
    in_features, out_features = 32, 64
    weight = jnp.zeros((out_features, in_features))
    omega_0 = 30.0

    # Test first layer initialization
    first_layer = siren_weight_init(weight, omega_0, is_first=True, key=key)
    expected_bound_first = 1.0 / in_features
    assert first_layer.shape == (out_features, in_features)
    assert jnp.all(first_layer >= -expected_bound_first)
    assert jnp.all(first_layer <= expected_bound_first)

    # Test subsequent layer initialization
    other_layer = siren_weight_init(weight, omega_0, is_first=False, key=key)
    expected_bound_other = jnp.sqrt(6.0 / in_features) / omega_0
    assert other_layer.shape == (out_features, in_features)
    assert jnp.all(other_layer >= -expected_bound_other)
    assert jnp.all(other_layer <= expected_bound_other)


def test_sine_layer_initialization():
    key = jr.PRNGKey(0)
    in_features, out_features = 32, 64
    omega_0 = 30.0

    # Test first layer
    first_layer = SineLayer(
        in_features=in_features,
        out_features=out_features,
        is_first=True,
        omega_0=omega_0,
        key=key,
    )
    expected_bound_first = 1.0 / in_features
    assert jnp.all(first_layer.linear.weight >= -expected_bound_first)
    assert jnp.all(first_layer.linear.weight <= expected_bound_first)

    # Test subsequent layer
    other_layer = SineLayer(
        in_features=in_features,
        out_features=out_features,
        is_first=False,
        omega_0=omega_0,
        key=key,
    )
    expected_bound_other = jnp.sqrt(6.0 / in_features) / omega_0
    assert jnp.all(other_layer.linear.weight >= -expected_bound_other)
    assert jnp.all(other_layer.linear.weight <= expected_bound_other)


def test_siren_network_initialization():
    key = jr.PRNGKey(0)
    in_features = 2
    hidden_features = 32
    hidden_layers = 3
    out_features = 1
    omega_0 = 30.0

    model = Siren(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        omega_0=omega_0,
        key=key,
    )

    # Test first layer bounds
    first_layer = model.layers[0]
    expected_bound_first = 1.0 / in_features
    assert jnp.all(first_layer.linear.weight >= -expected_bound_first)
    assert jnp.all(first_layer.linear.weight <= expected_bound_first)

    # Test hidden layer bounds
    for layer in model.layers[1:-1]:
        expected_bound = jnp.sqrt(6.0 / hidden_features) / omega_0
        assert jnp.all(layer.linear.weight >= -expected_bound)
        assert jnp.all(layer.linear.weight <= expected_bound)


def test_modulated_sine_layer():
    key = jr.PRNGKey(0)
    in_features = 32
    out_features = 64
    omega_0 = 30.0

    # Test with both modulations
    layer = ModulatedSineLayer(
        in_features=in_features,
        out_features=out_features,
        is_first=True,
        omega_0=omega_0,
        modulate_scale=True,
        modulate_shift=True,
        key=key,
    )

    assert layer.film.scale.shape == (out_features,)
    assert layer.film.shift.shape == (out_features,)
    assert jnp.all(layer.film.scale == 1.0)
    assert jnp.all(layer.film.shift == 0.0)

    # Test with scale only
    layer_scale = ModulatedSineLayer(
        in_features=in_features,
        out_features=out_features,
        is_first=True,
        omega_0=omega_0,
        modulate_scale=True,
        modulate_shift=False,
        key=key,
    )
    assert isinstance(layer_scale.film.scale, jnp.ndarray)
    assert isinstance(layer_scale.film.shift, float)
    assert layer_scale.film.scale.shape == (out_features,)
    assert layer_scale.film.shift == 0.0

    # Test with shift only
    layer_shift = ModulatedSineLayer(
        in_features=in_features,
        out_features=out_features,
        is_first=True,
        omega_0=omega_0,
        modulate_scale=False,
        modulate_shift=True,
        key=key,
    )
    assert isinstance(layer_shift.film.scale, float)
    assert isinstance(layer_shift.film.shift, jnp.ndarray)
    assert layer_shift.film.scale == 1.0
    assert layer_shift.film.shift.shape == (out_features,)


def test_latent_modulated_siren():
    key = jr.PRNGKey(0)
    in_features = 2
    hidden_features = 32
    hidden_layers = 3
    out_features = 1
    latent_dim = 16
    omega_0 = 30.0

    model = LatentModulatedSiren(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        latent_dim=latent_dim,
        omega_0=omega_0,
        key=key,
    )

    # Test latent vector initialization
    assert model.latent_vector.shape == (latent_dim,)
    assert jnp.all(model.latent_vector == 0.0)

    # Test FiLM generator output dimensions
    n_film_layers = hidden_layers + 1

    # Check that latent vector is initalized to zero
    assert jnp.allclose(model.latent_vector, 0.0)
    film_params = model.compute_film_params(model.latent_vector)



    assert len(film_params) == n_film_layers
    for param in film_params:
        assert param.scale.shape == (hidden_features,)
        assert param.shift.shape == (hidden_features,)




def test_invalid_modulation_config():
    key = jr.PRNGKey(0)
    with pytest.raises(ValueError):
        LatentModulatedSiren(
            in_features=2,
            hidden_features=32,
            hidden_layers=3,
            out_features=1,
            latent_dim=16,
            modulate_scale=False,
            modulate_shift=False,
            key=key,
        )

if __name__ == "__main__":
    test_siren_weight_init()
    test_sine_layer_initialization()
    test_siren_network_initialization()
    test_modulated_sine_layer()
    test_latent_modulated_siren()
    test_invalid_modulation_config()
