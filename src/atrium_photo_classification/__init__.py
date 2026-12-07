"""Coarse content classification of archaeological photographs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("atrium-photo-classification")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0"

NAME = "atrium-photo-classification"
REPOSITORY = "https://github.com/arubrno/atrium-photo-classification"
