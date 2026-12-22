"""Photographs are conformed to the supported shapes, and refused when they cannot be."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from iris360.errors import InvalidReferenceError
from iris360.inputs.images import normalize_image
from iris360.inputs.views import conform_size, conform_view
from iris360.recipe import VIEW_SHAPES
from iris360.reference import Reference


@pytest.mark.parametrize(
    ("size", "shape"),
    [((4032, 3024), (1152, 864)), ((3024, 4032), (864, 1152)), ((1920, 1080), (1280, 720)), ((800, 800), (1024, 1024)),
     ((6000, 2000), (1728, 576)), ((1440, 720), (1440, 720))],
)  # fmt: skip
def test_photographs_conform_to_the_supported_shape_of_the_nearest_aspect(
    size: tuple[int, int], shape: tuple[int, int]
) -> None:
    """Photographs conform to the supported shape of the nearest aspect."""
    view = conform_size(size[0], size[1], VIEW_SHAPES)
    assert view.size == shape
    assert view.resized[0] >= shape[0]
    assert view.resized[1] >= shape[1]


def test_a_photograph_at_a_supported_shape_is_left_alone() -> None:
    """A photograph at a supported shape is left alone."""
    view = conform_view(Image.new("RGB", (1440, 720), "blue"), VIEW_SHAPES)
    assert view.image.size == (1440, 720)
    assert view.notes == ()


@pytest.mark.parametrize(
    ("size", "how"),
    [((4032, 3024), "(Lanczos)"), ((1920, 1080), "(Lanczos)"), ((1200, 1000), "(Lanczos, centre crop)")],
)
def test_the_note_names_a_crop_only_when_there_is_one(size: tuple[int, int], how: str) -> None:
    """A photograph of a supported aspect is only resized, and its note says so; another is also cropped."""
    view = conform_view(Image.new("RGB", size, "blue"), VIEW_SHAPES)
    assert view.notes[-1].endswith(how)


def test_rotation_transparency_and_bit_depth_are_normalized_and_noted() -> None:
    """Rotation transparency and bit depth are normalized and noted."""
    rotated = Image.new("RGB", (200, 100))
    exif = rotated.getexif()
    exif[0x0112] = 6
    data = io.BytesIO()
    rotated.save(data, format="JPEG", exif=exif.tobytes())
    upright = normalize_image(data.getvalue())
    assert upright.image.size == (100, 200)
    assert "rotated upright (EXIF orientation 6)" in upright.notes
    clear = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    assert normalize_image(clear).notes == ("transparent areas filled with white",)
    deep = Image.fromarray(np.full((100, 100), 65535, dtype=np.uint16)).convert("I;16")
    assert "16-bit samples reduced to 8 bits" in normalize_image(deep).notes


@pytest.mark.parametrize(("size", "reason"), [((40, 40), "at least 64 px"), ((900, 100), "at most 8:1")])
def test_photographs_too_small_or_too_elongated_are_refused(size: tuple[int, int], reason: str) -> None:
    """Photographs too small or too elongated are refused."""
    with pytest.raises(InvalidReferenceError, match=reason):
        normalize_image(Image.new("RGB", size))


def test_arrays_and_tensors_are_accepted_like_images() -> None:
    """Arrays and tensors are accepted like images."""
    shapes = ((128, 128),)
    image = Reference.conformed(Image.new("RGB", (128, 128), (255, 0, 0)), shapes)
    array = Reference.conformed(np.tile(np.array([1.0, 0.0, 0.0]), (128, 128, 1)), shapes)
    tensor = Reference.conformed(torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1).expand(3, 128, 128).bfloat16(), shapes)
    assert image.digest == array.digest == tensor.digest
    assert tuple(image.pixels.shape) == (1, 3, 128, 128)
    with pytest.raises(InvalidReferenceError, match="values in"):
        Reference.conformed(np.full((128, 128, 3), 2.0), shapes)
    with pytest.raises(InvalidReferenceError, match="cannot read"):
        Reference.conformed(42, shapes)  # type: ignore[arg-type]
    assert Reference.sequence("a.jpg") == ("a.jpg",)
    assert Reference.sequence(["a.jpg", "b.jpg"]) == ("a.jpg", "b.jpg")
