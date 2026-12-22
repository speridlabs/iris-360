"""Reading photographs as the models expect them: upright, 8-bit, sRGB, opaque RGB."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from iris360.errors import InvalidReferenceError

MIN_IMAGE_SIDE: Final = 64
"""Shortest side a photograph may have, in pixels."""

MAX_IMAGE_ASPECT: Final = 8
"""Largest ratio between the longer and the shorter side of a photograph."""

MAX_INPUT_AREA: Final = 120_000_000
"""Largest number of pixels a photograph may hold (larger files are refused before they are decoded)."""

EXIF_ORIENTATION: Final = 0x0112
BACKGROUND: Final = (255, 255, 255)
ALPHA: Final = ("RGBA", "LA", "PA", "RGBa")
PROFILED: Final = ("RGB", "RGBA", "CMYK", "L")
SRGB_NAMES: Final = ("srgb", "61966-2-1", "61966-2.1")
SIXTEEN_BIT: Final = ("I;16", "I;16B", "I;16L", "I;16N")
IMAGE_RANK: Final = 3
"""An image array is (height, width, channels)."""
BATCHED_RANK: Final = 4
"""A batch of one image is (1, height, width, channels)."""
OPAQUE: Final = 255
"""The 8-bit alpha of a fully opaque pixel."""
SRGB: Final = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))

type ImageSource = str | Path | bytes | Image.Image
"""A photograph as a path, encoded bytes or a PIL image."""


@dataclass(frozen=True, slots=True)
class NormalizedImage:
    """A photograph after normalization.

    Attributes:
        image: Upright 8-bit sRGB RGB image.
        notes: What was changed, in order (rotation, bit depth, colour profile, transparency).
    """

    image: Image.Image
    notes: tuple[str, ...] = ()


def normalize_image(source: ImageSource) -> NormalizedImage:
    """Read a photograph and bring it to upright 8-bit sRGB RGB.

    Args:
        source: Path, encoded bytes or PIL image.

    Returns:
        The image and the notes of every change.

    Raises:
        InvalidReferenceError: The file is unreadable, too large, too small, too elongated or of an unsupported
            mode.
    """
    image, notes = open_image(source), []
    _check_geometry(image)

    orientation = image.getexif().get(EXIF_ORIENTATION)
    image = ImageOps.exif_transpose(image)
    if orientation not in (None, 1):
        notes.append(f"rotated upright (EXIF orientation {orientation})")
    if image.mode in SIXTEEN_BIT:
        image = Image.fromarray((np.asarray(image, dtype=np.uint32) // 257).astype(np.uint8))
        notes.append("16-bit samples reduced to 8 bits")
    if image.mode in ("I", "F"):
        msg = f"unsupported image mode {image.mode}; convert it to RGB"
        raise InvalidReferenceError(msg)
    if image.mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")

    image, converted = _srgb(image)
    if converted:
        notes.append(converted)
    if image.mode in ALPHA:
        return _flattened(image, notes)
    if image.mode != "RGB":
        notes.append(f"converted from {image.mode} to RGB")
        image = image.convert("RGB")
    return NormalizedImage(image, tuple(notes))


def array_image(array: np.ndarray) -> Image.Image:
    """Build a PIL image from an HWC array of uint8, or of floats in [0, 1].

    Args:
        array: (H, W, C) or (1, H, W, C) with 1, 3 or 4 channels.

    Returns:
        The image.

    Raises:
        InvalidReferenceError: The array is not one image of a supported dtype and range.
    """
    pixels = np.asarray(array)
    if pixels.ndim == BATCHED_RANK and pixels.shape[0] == 1:
        pixels = pixels[0]
    if pixels.ndim != IMAGE_RANK or pixels.shape[2] not in (1, 3, 4):
        msg = f"a photograph array is (H, W, C) with 1, 3 or 4 channels, got {array.shape}"
        raise InvalidReferenceError(msg)
    if np.issubdtype(pixels.dtype, np.floating):
        if pixels.size and (float(pixels.min()) < 0.0 or float(pixels.max()) > 1.0):
            msg = "a float photograph array holds values in [0, 1]"
            raise InvalidReferenceError(msg)
        pixels = np.round(pixels.astype(np.float32) * np.float32(255.0)).astype(np.uint8)
    elif pixels.dtype != np.uint8:
        msg = f"an integer photograph array is uint8, got {pixels.dtype}"
        raise InvalidReferenceError(msg)
    pixels = np.ascontiguousarray(pixels)
    return Image.fromarray(pixels[..., 0] if pixels.shape[2] == 1 else pixels)


def open_image(source: ImageSource) -> Image.Image:
    """Open a photograph fully into memory, refusing files above `MAX_INPUT_AREA` pixels before decoding them.

    Args:
        source: Path, encoded bytes or PIL image (returned as it is).

    Returns:
        The decoded image.

    Raises:
        InvalidReferenceError: The file cannot be read or is too large.
    """
    if isinstance(source, Image.Image):
        return source
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(source) if isinstance(source, bytes) else Path(source)) as file:
                _check_area(file.width, file.height)
                file.load()
                return file.copy()
    except Image.DecompressionBombError as error:
        msg = f"a photograph may hold at most {MAX_INPUT_AREA:,} pixels"
        raise InvalidReferenceError(msg) from error
    except (OSError, UnidentifiedImageError) as error:
        msg = f"not a readable image: {error}"
        raise InvalidReferenceError(msg) from error


def _check_geometry(image: Image.Image) -> None:
    _check_area(image.width, image.height)
    if min(image.size) < MIN_IMAGE_SIDE:
        msg = f"a photograph needs at least {MIN_IMAGE_SIDE} px per side"
        raise InvalidReferenceError(msg)
    if max(image.size) / min(image.size) > MAX_IMAGE_ASPECT:
        msg = f"a photograph's aspect ratio may be at most {MAX_IMAGE_ASPECT}:1"
        raise InvalidReferenceError(msg)


def _check_area(width: int, height: int) -> None:
    if width * height > MAX_INPUT_AREA:
        msg = f"a photograph may hold at most {MAX_INPUT_AREA:,} pixels, this one {width * height:,}"
        raise InvalidReferenceError(msg)


def _flattened(image: Image.Image, notes: list[str]) -> NormalizedImage:
    layer = image.convert("RGBA")
    flat = Image.new("RGB", layer.size, BACKGROUND)
    flat.paste(layer, mask=layer.getchannel("A"))
    if int(np.asarray(layer.getchannel("A")).min()) < OPAQUE:
        notes.append("transparent areas filled with white")
    return NormalizedImage(flat, tuple(notes))


def _srgb(image: Image.Image) -> tuple[Image.Image, str]:
    if image.mode == "LA":
        return _grey_alpha_srgb(image)
    data = image.info.get("icc_profile")
    if not data or image.mode not in PROFILED:
        return image, ""
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(data))
        name = (ImageCms.getProfileDescription(profile) or "").strip()
    except (OSError, ImageCms.PyCMSError):
        return image, ""
    if any(mark in name.lower() for mark in SRGB_NAMES):
        return image, ""
    mode, intent = "RGBA" if image.mode == "RGBA" else "RGB", ImageCms.Intent.RELATIVE_COLORIMETRIC
    try:
        converted = ImageCms.ImageCmsTransform(profile, SRGB, image.mode, mode, intent).apply(image)
    except (OSError, TypeError, ValueError) as error:
        msg = f"the colour profile {name or '(unnamed)'} cannot be converted: {error}"
        raise InvalidReferenceError(msg) from error
    converted.info.pop("icc_profile", None)
    return converted, f"colours converted from {name or 'the embedded profile'} to sRGB"


def _grey_alpha_srgb(image: Image.Image) -> tuple[Image.Image, str]:
    grey = image.getchannel("L")
    grey.info["icc_profile"] = image.info.get("icc_profile")
    converted, note = _srgb(grey)
    if not note:
        return image, ""
    with_alpha = converted.convert("RGBA")
    with_alpha.putalpha(image.getchannel("A"))
    return with_alpha, note
