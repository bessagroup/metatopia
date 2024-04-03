from .__version__ import __version__
from ._src.base import (Domain, 
                        Problem,
                        TopOptConfig)
from ._src.logger import logger
import jax

_backend = jax.default_backend()
logger.info(f"Running version {__version__} on the {_backend.upper()}.")
del _backend

# Import the core functionality
from .dataset import generate_sinusoids, generate_sin_tasks
from .models import create_simple_mlp_model, Siren
from .filters.filters import get_hoyer_filter
from . import problems as problems, filters as filters, solver as solver
