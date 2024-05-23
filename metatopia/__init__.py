from metatopia.__version__ import __version__
from metatopia._src.base import (
    Problem,
    TopOptResult,
    TopOptConfig,
    DatasetConfig,
    LearnerConfig,
    TaskGenerator,
)
from metatopia._src.logger import logger

try:
    import jax
    _backend = jax.default_backend()
    logger.info(f"Running version {__version__} on the {_backend.upper()}.")
    del _backend
except ImportError:
    logger.error("JAX not found. Please install JAX to use Metatopia.")

# Import the core modules
from metatopia import (task_generation, filters, solver, models, utils,
                       learners)
