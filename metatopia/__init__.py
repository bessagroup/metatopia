from metatopia.__version__ import __version__
from metatopia._src.base import (
    DatasetConfig,
    ExperimentConfig,
    LearnerConfig,
    Problem,
    TaskGenerator,
    TopOptConfig,
    TopOptResult,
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
from metatopia import (
    dataset,
    filters,
    learners,
    models,
    solver,
    task_generation,
    utils,
)
