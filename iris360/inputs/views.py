"""Conforming photographs to the shapes the models take.

Each photograph is resized (Lanczos) so that it covers the supported shape of the nearest aspect ratio and is then
centre-cropped to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image

from iris360.errors import InvalidReferenceError
from iris360.inputs.images import normalize_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iris360.inputs.images import ImageSource


@dataclass(frozen=True, slots=True)
class ViewSize:
    """Where a photograph goes on its way to a supported shape.

    Attributes:
        source: Width and height of the photograph.
        resized: Width and height after the resize.
        box: Crop box (left, top, right, bottom) inside the resized photograph.
    """

    source: tuple[int, int]
    resized: tuple[int, int]
    box: tuple[int, int, int, int]

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the conformed photograph."""
        return self.box[2] - self.box[0], self.box[3] - self.box[1]


@dataclass(frozen=True, slots=True)
class PreparedView:
    """A photograph as the model encodes it.

    Attributes:
        image: RGB image at a supported shape.
        geometry: How it got there.
        notes: Every change made to the photograph, in order.
    """

    image: Image.Image
    geometry: ViewSize
    notes: tuple[str, ...]


def conform_size(width: int, height: int, shapes: Sequence[tuple[int, int]]) -> ViewSize:
    """Choose the supported shape of the nearest aspect ratio and the resize and crop that reach it.

    Args:
        width: Photograph width.
        height: Photograph height.
        shapes: Supported (width, height) shapes.

    Returns:
        The resize and the crop box.

    Raises:
        InvalidReferenceError: The sides are not positive or no shape is given.
    """
    if min(width, height) < 1 or not shapes:
        msg = "a photograph has positive sides and the model at least one supported shape"
        raise InvalidReferenceError(msg)
    if (width, height) in shapes:
        return ViewSize((width, height), (width, height), (0, 0, width, height))
    aspect = math.log(width / height)
    target_width, target_height = min(shapes, key=lambda shape: abs(math.log(shape[0] / shape[1]) - aspect))
    scale = max(target_width / width, target_height / height)
    resized = (max(target_width, round(width * scale)), max(target_height, round(height * scale)))
    left, top = (resized[0] - target_width) // 2, (resized[1] - target_height) // 2
    return ViewSize((width, height), resized, (left, top, left + target_width, top + target_height))


def conform_view(source: ImageSource, shapes: Sequence[tuple[int, int]]) -> PreparedView:
    """Normalize a photograph and conform it to the nearest supported shape.

    Args:
        source: Path, encoded bytes or PIL image.
        shapes: Supported (width, height) shapes.

    Returns:
        The conformed photograph and its notes.
    """
    normalized = normalize_image(source)
    image = normalized.image
    geometry = conform_size(image.width, image.height, shapes)
    if geometry.resized != geometry.source:
        image = image.resize(geometry.resized, Image.Resampling.LANCZOS)
    if geometry.size != image.size:
        image = image.crop(geometry.box)
    change = conform_note(geometry)
    return PreparedView(image, geometry, (*normalized.notes, *((change,) if change else ())))


def conform_note(size: ViewSize) -> str:
    """Describe what conforming did to a photograph, or return an empty string when nothing changed."""
    steps = [
        step
        for step, done in (("Lanczos", size.resized != size.source), ("centre crop", size.size != size.resized))
        if done
    ]
    if not steps:
        return ""
    return (
        f"conformed from {size.source[0]} x {size.source[1]} to the supported shape {size.size[0]} x {size.size[1]} "
        f"({', '.join(steps)})"
    )
