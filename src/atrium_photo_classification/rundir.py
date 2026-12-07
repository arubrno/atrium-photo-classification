"""The run directory every command writes into."""

import shutil
from pathlib import Path

from .errors import ToolError


def prepare(path: Path, overwrite: bool) -> Path:
    """Create the run directory; refuse a non-empty one unless overwrite."""
    path = Path(path)
    if path.exists() and not path.is_dir():
        raise ToolError(f"run directory {path} exists and is not a directory")
    if path.is_dir() and any(path.iterdir()):
        if not overwrite:
            raise ToolError(
                f"run directory {path} is not empty; use --overwrite")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
