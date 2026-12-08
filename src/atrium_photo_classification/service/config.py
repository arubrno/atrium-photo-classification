"""Environment configuration and startup validation for the HTTP service."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .. import embeddings as em
from ..errors import ToolError

DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"
DEFAULT_MAX_UPLOAD_MB = 50.0
DEFAULT_MAX_IMAGES = 100
DEFAULT_GRACEFUL_SHUTDOWN_S = 20


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _opt_str(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name, "").strip()
    return raw or None


def _pos_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        raise ToolError(f"{name} must be a positive integer, got {raw!r}") \
            from None
    if val < 1:
        raise ToolError(f"{name} must be a positive integer, got {raw!r}")
    return val


def _pos_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        raise ToolError(f"{name} must be a positive number, got {raw!r}") \
            from None
    if not (val > 0) or val == float("inf"):
        raise ToolError(f"{name} must be a positive number, got {raw!r}")
    return val


@dataclass(frozen=True)
class Config:
    port: int = DEFAULT_PORT
    host: str = DEFAULT_HOST
    model_dir: Path | None = None
    model_repo: str | None = None
    model_revision: str | None = None
    device: str = "auto"
    precision: str = "fp32"
    batch_size: int = em.BATCH
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB
    max_images: int = DEFAULT_MAX_IMAGES
    graceful_shutdown_s: int = DEFAULT_GRACEFUL_SHUTDOWN_S

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Parse and validate service configuration from environment variables."""
    src = os.environ if env is None else env
    port = _pos_int(src, "PORT", DEFAULT_PORT)
    if port > 65535:
        raise ToolError(f"PORT must be between 1 and 65535, got {port}")
    host = _opt_str(src, "HOST") or DEFAULT_HOST
    model_dir_raw = _opt_str(src, "MODEL_DIR")
    model_dir = Path(model_dir_raw) if model_dir_raw else None
    model_repo = _opt_str(src, "MODEL_REPO")
    model_revision = _opt_str(src, "MODEL_REVISION")
    if model_dir is None and model_repo is None:
        raise ToolError(
            "no model configured: set MODEL_DIR or MODEL_REPO")
    if model_dir is not None and not model_dir.is_dir():
        raise ToolError(f"MODEL_DIR does not exist or is not a directory: "
                        f"{model_dir}")
    device = (_opt_str(src, "DEVICE") or "auto").lower()
    precision = (_opt_str(src, "PRECISION") or "fp32").lower()
    resolved = em.resolve_device(device, _cuda_available())
    em.check_precision(precision, resolved)
    batch_size = _pos_int(src, "BATCH_SIZE", em.BATCH)
    max_upload_mb = _pos_float(src, "MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB)
    max_images = _pos_int(src, "MAX_IMAGES", DEFAULT_MAX_IMAGES)
    graceful = _pos_int(src, "GRACEFUL_SHUTDOWN_S",
                        DEFAULT_GRACEFUL_SHUTDOWN_S)
    return Config(
        port=port,
        host=host,
        model_dir=model_dir,
        model_repo=model_repo,
        model_revision=model_revision,
        device=device,
        precision=precision,
        batch_size=batch_size,
        max_upload_mb=max_upload_mb,
        max_images=max_images,
        graceful_shutdown_s=graceful,
    )
