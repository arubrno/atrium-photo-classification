"""HTTP prediction service (FastAPI) over the classification core."""

from .app import create_app
from .config import Config, load_config

__all__ = ["Config", "create_app", "load_config"]
