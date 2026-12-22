"""Panoramas are written as PNG or JPEG with the metadata 360-degree viewers read."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from PIL import Image

from iris360.errors import InvalidRequestError
from iris360.panorama import Panorama

if TYPE_CHECKING:
    from pathlib import Path


def panorama() -> Panorama:
    """Return a small panorama of a gradient."""
    return Panorama(torch.rand(32, 64, 3), torch.zeros(1, 8 * 6, 128))


def test_a_png_carries_srgb_gpano_and_the_description(tmp_path: Path) -> None:
    """A PNG carries sRGB GPano and the description."""
    path = panorama().save(tmp_path / "out" / "lake", description="a lake")
    assert path.suffix == ".png"
    with Image.open(path) as image:
        assert image.size == (64, 32)
        assert image.info.get("icc_profile")
        assert "GPano:ProjectionType>equirectangular" in image.info["XML:com.adobe.xmp"]
        assert image.info["Description"] == "a lake"


def test_a_jpeg_needs_its_quality_and_a_png_refuses_one(tmp_path: Path) -> None:
    """A JPEG needs its quality and a PNG refuses one."""
    assert panorama().save(tmp_path / "lake.jpg", quality=90).exists()
    with pytest.raises(InvalidRequestError, match="explicit quality"):
        panorama().save(tmp_path / "lake.jpg")
    with pytest.raises(InvalidRequestError, match="PNG is lossless"):
        panorama().save(tmp_path / "lake.png", quality=90)
    with pytest.raises(InvalidRequestError, match="PNG or JPEG"):
        panorama().save(tmp_path / "lake.webp")


def test_the_image_rounds_to_eight_bits() -> None:
    """The image rounds to eight bits."""
    image = Panorama(torch.full((2, 4, 3), 0.5), torch.zeros(1, 1, 128)).image()
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (128, 128, 128)
