from .__version__ import __version__
from ._src.base import (
    Problem,
    TopOptResult,
    TopOptConfig,
    DatasetConfig,
    LearnerConfig,
    TaskGenerator,
)
from ._src.logger import logger
import jax

_backend = jax.default_backend()
logger.info(f"Running version {__version__} on the {_backend.upper()}.")
del _backend

# Import the core functionality
from . import (dataset as dataset, filters as filters, solver as solver, models
               as models, utils as utils)
