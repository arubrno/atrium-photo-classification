"""Entry point for `python -m atrium_photo_classification.service`."""

import sys

import uvicorn

from ..errors import ToolError
from .app import create_app
from .config import load_config


def main() -> int:
    try:
        cfg = load_config()
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        timeout_graceful_shutdown=cfg.graceful_shutdown_s,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
