"""
Neural topology optimization models.
"""
from .common import compute_fan_in_and_fan_out
from .context_mlp import ContextMLP
from .fourier_mlp import FourierFeatures, FourierMLP
from .siren import (
    FiLM,
    LatentModulatedSiren,
    ModulatedSineLayer,
    ModulatedSiren,
    ResidualSiren,
    SineLayer,
    Siren,
    siren_weight_init,
)
from .cnn import CNNModel as CNN
from .pixel import PixelModel


__all__ = [
    "ContextMLP",
    "FiLM",
    "Siren",
    "ResidualSiren",
    "ModulatedSiren",
    "LatentModulatedSiren",
    "ModulatedSineLayer",
    "SineLayer",
    "FourierFeatures",
    "FourierMLP",
    "siren_weight_init",
    "CNN",
    "PixelModel",
]
