from functools import lru_cache

from src.logger import logger
from src.model_registry import load_production_model


@lru_cache(maxsize=1)
def get_model():
    """
    Loads the production model only once.

    FastAPI reuses this cached model for all requests.
    """

    logger.info("=" * 60)
    logger.info("Loading Production Model...")
    logger.info("=" * 60)

    model = load_production_model()

    logger.info("Production Model Loaded Successfully")

    return model