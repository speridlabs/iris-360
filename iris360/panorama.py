"""The result of a request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from PIL import Image

from iris360.saving import write_image

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.text.enhancer import EnhancedPrompt


@dataclass(frozen=True, slots=True)
class Panorama:
    """A 360-degree equirectangular panorama.

    The centre of the image looks straight ahead (where the first photograph is placed, unless the caption names
    directions and so sets the heading itself), the left and right edges meet behind the viewer, the top row is the
    zenith and the bottom row the nadir.

    Attributes:
        rgb: (H, W, 3) float32 in [0, 1] with W = 2H, on the decoder's device.
        latents: (1, T, 128) denoised tokens of the canvas (target width plus a 32-pixel seam overlap), bfloat16.
        notes: What the request changed on its way to the model: conformed photographs, a shortened prompt.
        prompt: The prompt sent to the model and whether the prompt enhancer rewrote it (``prompt.text``,
            ``prompt.rewritten``, ``prompt.reason``); None when the panorama was made without a model's request path.
    """

    rgb: torch.Tensor
    latents: torch.Tensor
    notes: tuple[str, ...] = ()
    prompt: EnhancedPrompt | None = None

    @property
    def width(self) -> int:
        """Width in pixels."""
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        """Height in pixels (half the width)."""
        return int(self.rgb.shape[0])

    def image(self) -> Image.Image:
        """Return the panorama as an 8-bit RGB PIL image."""
        pixels = (self.rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu().contiguous()
        return Image.fromarray(pixels.numpy())

    def save(self, path: str | Path, *, quality: int | None = None, description: str = "") -> Path:
        """Write the panorama with an sRGB profile and GPano metadata, so 360-degree viewers open it as one.

        Args:
            path: ``.png`` (default) or ``.jpg`` / ``.jpeg``.
            quality: JPEG quality from 1 to 95; required for JPEG, refused for PNG.
            description: Text stored in the file, for instance the prompt.

        Returns:
            The written path.

        Example:
            >>> panorama.save("lake.png")  # doctest: +SKIP
            PosixPath('lake.png')
        """
        return write_image(self.image(), path, quality=quality, description=description)
