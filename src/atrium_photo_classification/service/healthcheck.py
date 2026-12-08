"""Container healthcheck probe (`python -m ...service.healthcheck`)."""

import os
import sys
import urllib.error
import urllib.request

from .config import DEFAULT_PORT


def main() -> int:
    port = os.environ.get("PORT", str(DEFAULT_PORT)).strip() or str(
        DEFAULT_PORT)
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=4) as resp:
            return 0 if resp.status == 200 else 1
    except (urllib.error.URLError, OSError):
        return 1


if __name__ == "__main__":
    sys.exit(main())
