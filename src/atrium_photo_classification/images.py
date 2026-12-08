"""Finding input images and giving them stable ids."""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .errors import ToolError

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageRef:
    id: str     # POSIX path relative to the input root
    path: Path


def discover(args: list[str]) -> list[ImageRef]:
    """Images from files, directories (recursive) and @list files.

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
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in EXTENSIONS:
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


def decode(data: bytes) -> tuple[Image.Image, str]:
    """Decode image bytes as RGB; return the image and SHA-256 of the bytes."""
    digest = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return im.convert("RGB"), digest


def load(path: Path) -> tuple[Image.Image, str]:
    """Decode an image file as RGB; return it with the SHA-256 of the file."""
    return decode(Path(path).read_bytes())


def set_digest(digests: dict[str, str]) -> str:
    """Checksum of an image set: SHA-256 of sorted 'id<TAB>sha256' lines."""
    lines = "".join(f"{i}\t{digests[i]}\n" for i in sorted(digests))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()
