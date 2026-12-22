"""Seamless decoding of panorama latents across the 0/360-degree seam."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, override

import torch

from iris360.component import Component
from iris360.diffusion.conditioning import TOKENS_RANK, Latents
from iris360.utils.latents import CHANNELS, OVERLAP, grid, unpack

if TYPE_CHECKING:
    from iris360.vae.autoencoder import Autoencoder

VAE_SCALE: Final = 8
CONTEXT_PIXELS: Final = 256
"""Pixels of the opposite side of the seam given to the VAE on each edge, so its convolutions see a closed ring."""


class Decoder(Component[Latents, torch.Tensor]):
    """Decode panorama tokens into an RGB panorama whose left and right edges meet without a seam.

    The latents are padded with 256 pixels of the opposite edge on both sides before decoding, the padding is cut
    away, and the 32-pixel overlap the canvas carries past the seam is cross-faded into its start.

    Args:
        autoencoder: The shared VAE.
        tiled: Decode in overlapping tiles: 4.0 GiB instead of 27.4 GiB at 3200 x 1600, at the cost of a slightly
            different, sometimes visible, result on smooth skies.
    """

    def __init__(self, autoencoder: Autoencoder, *, tiled: bool = False) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        self.autoencoder = autoencoder
        self.tiled = tiled

    @override
    def forward(self, x: Latents) -> torch.Tensor:
        """Decode tokens into (H, W, 3) float32 RGB in [0, 1], with W = 2H = the latents' width.

        Raises:
            ValueError: The tokens do not match the panorama geometry, or the decode is not finite.
        """
        raw = self.autoencoder.raw(self.unpacked(x.tokens, x.width))
        decoded = self.autoencoder.decode(self.extended(raw, x.width), tiled=self.tiled)
        expected = (x.width // 2, x.width + OVERLAP + 2 * CONTEXT_PIXELS)
        if decoded.shape[-2:] != expected or not bool(decoded.isfinite().all()):
            msg = "the VAE decode produced the wrong geometry or non-finite pixels"
            raise ValueError(msg)
        cropped = decoded[..., CONTEXT_PIXELS : CONTEXT_PIXELS + x.width + OVERLAP]
        return self.blended(cropped, x.width)[0].clamp(-1, 1).add(1).mul(0.5).permute(1, 2, 0).contiguous()

    @staticmethod
    def unpacked(tokens: torch.Tensor, width: int) -> torch.Tensor:
        """Unpack (1, T, 128) tokens into a float32 latent grid; refuse tokens of another geometry."""
        rows, columns = grid(width)
        if tokens.ndim != TOKENS_RANK or tokens.shape[0] != 1 or tokens.shape[1:] != (rows * columns, CHANNELS):
            msg = "the target tokens do not match the panorama geometry"
            raise ValueError(msg)
        return unpack(tokens, rows, columns).float()

    @staticmethod
    def extended(latents: torch.Tensor, width: int) -> torch.Tensor:
        """Pad each edge of the latents with the 256 pixels across the seam."""
        period, padding, overlap = width // VAE_SCALE, CONTEXT_PIXELS // VAE_SCALE, OVERLAP // VAE_SCALE
        left, right = latents[..., period - padding : period], latents[..., overlap : overlap + padding]
        return torch.cat((left, latents, right), dim=-1)

    @staticmethod
    def blended(pixels: torch.Tensor, width: int) -> torch.Tensor:
        """Cross-fade the 32-pixel overlap into the start of the panorama and drop it.

        Raises:
            ValueError: The pixels are not the canvas width plus the overlap.
        """
        if pixels.shape[-1] != width + OVERLAP:
            msg = "the seam blend needs the canvas width plus the overlap"
            raise ValueError(msg)
        alpha = (torch.arange(OVERLAP, device=pixels.device, dtype=pixels.dtype) / OVERLAP).reshape(1, 1, 1, -1)
        blended = pixels[..., -OVERLAP:] * (1 - alpha) + pixels[..., :OVERLAP] * alpha
        return torch.cat((blended, pixels[..., OVERLAP:width]), dim=-1)
