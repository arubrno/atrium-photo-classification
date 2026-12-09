"""Finding input images and giving them stable ids."""

import hashlib
import io
import os
import warnings as warnings_module
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from .errors import ToolError

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def visible_files(root: Path) -> list[Path]:
    """Files below root, sorted, without hidden entries.

    A file is left out when its name or the name of any directory between
    root and the file starts with '.'; hidden directories are not entered.
    The root itself may be hidden.
    """
    found: list[Path] = []
    for top, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        found.extend(Path(top) / f for f in files if not f.startswith("."))
    return sorted(found)


@dataclass(frozen=True)
class ImageRef:
    id: str     # POSIX path relative to the input root
    path: Path


def discover(args: list[str]) -> list[ImageRef]:
    """Images from files, directories (recursive) and @list files.

    Directory scans skip hidden files and directories (see
    visible_files); explicitly given files and list entries are kept.

    A file's id is its name, a file inside a directory gets its path
    relative to that directory, a path in a list file keeps the path as
    written, relative to the list file's directory.
    """
    refs: list[ImageRef] = []
    for a in args:
        if a.startswith("@"):
            lst = Path(a[1:])
            if not lst.is_file():
                raise ToolError(f"list file {lst} not found")
            for line in lst.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    refs.append(ImageRef(Path(line).as_posix(),
                                         lst.parent / line))
            continue
        p = Path(a)
        if p.is_dir():
            for f in visible_files(p):
                if f.suffix.lower() in EXTENSIONS:
                    refs.append(ImageRef(f.relative_to(p).as_posix(), f))
        elif p.is_file():
            refs.append(ImageRef(p.name, p))
        else:
            raise ToolError(f"input {p} not found")
    seen: set[str] = set()
    for r in refs:
        if r.id in seen:
            raise ToolError("duplicate image id", f"id {r.id!r}")
        seen.add(r.id)
    if not refs:
        raise ToolError("no input images found")
    return refs


class Decoded(NamedTuple):
    """A decoded image with the SHA-256 of its bytes and its warnings."""
    image: Image.Image      # 8-bit RGB
    sha256: str
    warnings: list[tuple[str, str]]   # (code, message)


_HIGH_INT = {"I;16", "I;16B", "I;16L", "I;16N", "I"}


def _source_bits(im: Image.Image, data: bytes) -> int:
    """Bits per sample in the file, where Pillow already reduced them."""
    if im.format == "TIFF":
        bps = im.tag_v2.get(258) if hasattr(im, "tag_v2") else None
        if isinstance(bps, tuple):
            return max(bps) if bps else 8
        return int(bps) if bps else 8
    if im.format == "PNG" and len(data) > 24:
        return data[24]    # IHDR bit depth
    return 8


def _to_8bit(im: Image.Image, data: bytes
             ) -> tuple[Image.Image, list[tuple[str, str]]]:
    warnings: list[tuple[str, str]] = []
    frames = getattr(im, "n_frames", 1)
    if frames > 1:
        im.seek(0)
        warnings.append(("first-frame-only",
                         f"the file has {frames} frames; only the first "
                         f"is used"))
    im.load()
    mode = im.mode
    if mode in _HIGH_INT:
        a = np.asarray(im).astype(np.int64)
        clipped = mode == "I" and (a.min() < 0 or a.max() > 65535)
        a = np.clip(a, 0, 65535)
        im = Image.fromarray(np.rint(a / 257).astype(np.uint8), "L")
        msg = f"{mode} image scaled linearly from 0-65535 to 0-255"
        if clipped:
            msg += "; values outside 0-65535 were limited"
        warnings.append(("bit-depth-reduced", msg))
    elif mode == "F":
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        if hi > lo:
            a = (np.nan_to_num(a, nan=lo) - lo) / (hi - lo) * 255
        else:
            a = np.zeros_like(a)
        im = Image.fromarray(np.rint(a).astype(np.uint8), "L")
        warnings.append(("float-rescaled",
                         f"floating-point image rescaled from "
                         f"{lo:g}-{hi:g} to 0-255"))
    else:
        bits = _source_bits(im, data)
        if bits > 8:
            warnings.append(("bit-depth-reduced",
                             f"{bits}-bit samples reduced to 8 bits"))
        if mode == "CMYK":
            warnings.append(("cmyk-uncalibrated",
                             "CMYK converted to RGB without colour "
                             "management"))
        if "A" in im.getbands() or "transparency" in im.info:
            warnings.append(("alpha-dropped",
                             "alpha channel or transparency discarded"))
    with warnings_module.catch_warnings():
        # Pillow's own notice on palette transparency; reported above.
        warnings_module.simplefilter("ignore", UserWarning)
        return im.convert("RGB"), warnings


def decode(data: bytes) -> Decoded:
    """Decode image bytes as 8-bit RGB without clipping high bit depths.

    Returns the image, the SHA-256 of the bytes and the conversions that
    changed or may have changed what the model sees, as (code, message).
    """
    digest = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        rgb, warnings = _to_8bit(im, data)
    return Decoded(rgb, digest, warnings)


def load(path: Path) -> Decoded:
    """Decode an image file as 8-bit RGB (see ``decode``)."""
    return decode(Path(path).read_bytes())


def set_digest(digests: dict[str, str]) -> str:
    """Checksum of an image set: SHA-256 of sorted 'id<TAB>sha256' lines."""
    lines = "".join(f"{i}\t{digests[i]}\n" for i in sorted(digests))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()
