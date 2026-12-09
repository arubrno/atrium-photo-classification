"""Decoding of image modes to 8-bit RGB and the warnings it reports."""

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from atrium_photo_classification import images as im_mod


def save(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def pixels(decoded):
    """Red channel of a decoded image, row by row."""
    return list(decoded.image.tobytes()[0::3])


def codes(decoded):
    return [c for c, _ in decoded.warnings]


def tiff_rgb48(px):
    """Uncompressed little-endian TIFF with 16 bits per RGB sample."""
    h, w, _ = px.shape
    data = px.astype("<u2").tobytes()
    tags = [(256, 3, 1, w), (257, 3, 1, h), (258, 3, 3, None),
            (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, None),
            (277, 3, 1, 3), (278, 3, 1, h), (279, 4, 1, len(data))]
    ifd = 8
    bps = ifd + 2 + len(tags) * 12 + 4
    start = bps + 6
    b = bytearray(b"II*\x00" + struct.pack("<I", ifd))
    b += struct.pack("<H", len(tags))
    for tag, typ, cnt, val in tags:
        if tag == 258:
            b += struct.pack("<HHII", tag, typ, cnt, bps)
        elif tag == 273:
            b += struct.pack("<HHII", tag, typ, cnt, start)
        elif typ == 3:
            b += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
        else:
            b += struct.pack("<HHII", tag, typ, cnt, val)
    b += struct.pack("<I", 0) + struct.pack("<HHH", 16, 16, 16) + data
    return bytes(b)


def png_rgb48(px):
    """PNG with 16 bits per RGB sample (Pillow cannot write one)."""
    h, w, _ = px.shape
    raw = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in px)

    def chunk(t, d):
        return (struct.pack(">I", len(d)) + t + d
                + struct.pack(">I", zlib.crc32(t + d)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_16bit_grey_is_scaled_not_clipped(fmt):
    a = np.array([[0, 257, 32768, 65535]], np.uint16)
    d = im_mod.decode(save(Image.fromarray(a), fmt))
    assert d.image.mode == "RGB"
    assert pixels(d) == [0, 1, 128, 255]
    assert codes(d) == ["bit-depth-reduced"]


def test_big_endian_16bit():
    im = Image.frombytes("I;16B", (2, 1),
                         np.array([32768, 65535], ">u2").tobytes())
    d = im_mod.decode(save(im, "TIFF"))
    assert pixels(d) == [128, 255]


def test_32bit_integer_limited():
    a = np.array([[-5, 32768, 65535, 100000]], np.int32)
    d = im_mod.decode(save(Image.fromarray(a, "I"), "TIFF"))
    assert pixels(d) == [0, 128, 255, 255]
    assert codes(d) == ["bit-depth-reduced"]
    assert "limited" in d.warnings[0][1]


def test_32bit_integer_in_range_not_limited():
    a = np.array([[0, 65535]], np.int32)
    d = im_mod.decode(save(Image.fromarray(a, "I"), "TIFF"))
    assert "limited" not in d.warnings[0][1]


def test_float_rescaled_min_max():
    a = np.array([[0.2, 0.5, 0.8]], np.float32)
    d = im_mod.decode(save(Image.fromarray(a, "F"), "TIFF"))
    lo, mid, hi = pixels(d)
    assert (lo, hi) == (0, 255) and mid in (127, 128)
    assert codes(d) == ["float-rescaled"]
    assert "0.2" in d.warnings[0][1] and "0.8" in d.warnings[0][1]


def test_constant_float_is_black():
    a = np.full((2, 2), 3.0, np.float32)
    d = im_mod.decode(save(Image.fromarray(a, "F"), "TIFF"))
    assert set(pixels(d)) == {0}


@pytest.mark.parametrize("data", [
    tiff_rgb48(np.array([[[65535, 32768, 0]]], np.uint16)),
    png_rgb48(np.array([[[65535, 32768, 0]]], np.uint16)),
])
def test_48bit_rgb_warned(data):
    d = im_mod.decode(data)
    r, g, b = d.image.getpixel((0, 0))
    assert (r, b) == (255, 0) and g in (127, 128)
    assert codes(d) == ["bit-depth-reduced"]
    assert d.warnings[0][1].startswith("16-bit")


def test_multipage_tiff_first_frame():
    pages = [Image.new("L", (4, 4), v) for v in (10, 20, 30)]
    buf = io.BytesIO()
    pages[0].save(buf, "TIFF", save_all=True, append_images=pages[1:])
    d = im_mod.decode(buf.getvalue())
    assert d.image.getpixel((0, 0)) == (10, 10, 10)
    assert codes(d) == ["first-frame-only"]
    assert "3 frames" in d.warnings[0][1]


def test_cmyk_warned():
    d = im_mod.decode(save(Image.new("CMYK", (4, 4), (0, 0, 0, 0)), "JPEG"))
    assert d.image.mode == "RGB"
    assert codes(d) == ["cmyk-uncalibrated"]


@pytest.mark.parametrize("im", [
    Image.new("RGBA", (4, 4), (10, 20, 30, 0)),
    Image.new("LA", (4, 4), (10, 0)),
])
def test_alpha_dropped(im):
    assert codes(im_mod.decode(save(im, "PNG"))) == ["alpha-dropped"]


def test_palette_transparency_dropped():
    im = Image.new("P", (4, 4), 1)
    im.info["transparency"] = 1
    assert codes(im_mod.decode(save(im, "PNG", transparency=1))) \
        == ["alpha-dropped"]


@pytest.mark.parametrize("mode,fmt", [
    ("RGB", "JPEG"), ("L", "JPEG"), ("RGB", "PNG"), ("L", "PNG"),
    ("P", "PNG"), ("1", "PNG"), ("L", "TIFF"), ("RGB", "TIFF"),
])
def test_8bit_unchanged_and_silent(mode, fmt):
    rng = np.random.default_rng(0)
    src = Image.fromarray(rng.integers(0, 256, (8, 8, 3), np.uint8)) \
        .convert(mode)
    data = save(src, fmt)
    d = im_mod.decode(data)
    with Image.open(io.BytesIO(data)) as ref:
        assert d.image.tobytes() == ref.convert("RGB").tobytes()
    assert d.warnings == []
