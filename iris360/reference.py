"""Photographs prepared for the reference encoder."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import torch
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from PIL import Image

from iris360.errors import InvalidReferenceError
from iris360.inputs.images import BATCHED_RANK, IMAGE_RANK, array_image, normalize_image
from iris360.inputs.views import conform_view

if TYPE_CHECKING:
    from collections.abc import Sequence

PROCESSOR: Final = Flux2ImageProcessor(vae_scale_factor=2 * 8)

type ReferenceLike = Reference | str | Path | Image.Image | np.ndarray | torch.Tensor
"""A photograph in any form a request accepts: a path, a PIL image, an HWC array, a CHW tensor in [0, 1] or uint8,
or an already prepared `Reference`."""


@dataclass(frozen=True, slots=True)
class Reference:
    """One photograph at a supported shape, normalized as the autoencoder expects images.

    Attributes:
        pixels: (1, 3, H, W) float32 in [-1, 1].
        digest: SHA-256 of the photograph's content and its preparation, the key of the encoder's cache.
        shape: (height, width) in pixels.
        note: What conforming changed, or an empty string.
    """

    pixels: torch.Tensor
    digest: str
    shape: tuple[int, int]
    note: str = ""

    @staticmethod
    def conformed(source: ReferenceLike, shapes: Sequence[tuple[int, int]]) -> Reference:
        """Prepare a photograph at the nearest of the supported shapes.

        Args:
            source: The photograph.
            shapes: Supported (width, height) shapes.

        Returns:
            The prepared photograph.

        Raises:
            InvalidReferenceError: The photograph cannot be read, or a prepared `Reference` is not at a trained
                shape.
        """
        if isinstance(source, Reference):
            height, width = source.shape
            if (width, height) not in shapes:
                msg = f"a prepared photograph of {width} x {height} px is not a supported shape; pass the image itself"
                raise InvalidReferenceError(msg)
            return source
        image = picture(source)
        view = conform_view(image, shapes)
        width, height = view.geometry.size
        hasher = hashlib.sha256(f"CONFORM:{image.width}:{image.height}:{width}:{height}:".encode())
        hasher.update(image.tobytes())
        prepared = view.image
        pixels = PROCESSOR.preprocess(prepared, height=prepared.height, width=prepared.width, resize_mode="crop")
        return Reference(pixels, hasher.hexdigest(), (prepared.height, prepared.width), "; ".join(view.notes))

    @staticmethod
    def sequence(value: ReferenceLike | Sequence[ReferenceLike]) -> tuple[ReferenceLike, ...]:
        """Turn one photograph or a sequence of photographs into a tuple.

        Args:
            value: A photograph or a sequence of them.

        Returns:
            The photographs in order.
        """
        if isinstance(value, Reference | str | Path | Image.Image | np.ndarray | torch.Tensor):
            return (value,)
        return tuple(value)


def picture(source: object) -> Image.Image:
    """Read any accepted photograph form into an upright 8-bit sRGB RGB image.

    Args:
        source: A path, PIL image, HWC array or CHW tensor.

    Returns:
        The normalized image.

    Raises:
        InvalidReferenceError: The source is of another type or cannot be read.
    """
    if isinstance(source, torch.Tensor):
        source = array_image(_hwc(source))
    elif isinstance(source, np.ndarray):
        source = array_image(source)
    if not isinstance(source, str | Path | Image.Image):
        msg = f"cannot read a photograph from {type(source).__qualname__}"
        raise InvalidReferenceError(msg)
    return normalize_image(source).image


def _hwc(tensor: torch.Tensor) -> np.ndarray:
    values = tensor.detach().cpu()
    if values.is_floating_point():
        values = values.float()  # numpy has no bfloat16
    if values.ndim == BATCHED_RANK and values.shape[0] == 1:
        values = values[0]
    if values.ndim != IMAGE_RANK:
        msg = f"a photograph tensor is one (C, H, W) image, got shape {tuple(tensor.shape)}"
        raise InvalidReferenceError(msg)
    return values.permute(1, 2, 0).contiguous().numpy()
