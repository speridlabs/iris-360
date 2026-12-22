"""The autoencoder in float32 with its batch-norm token statistics.

The normalization of latents is adapted from the FLUX.2 pipelines of diffusers (Copyright 2025 Black Forest Labs and
The HuggingFace Team, Apache License 2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

from iris360.component import Component
from iris360.utils.latents import patchify, unpatchify

if TYPE_CHECKING:
    from pathlib import Path


class Autoencoder(Component[torch.Tensor, torch.Tensor]):
    """Encode photographs into normalized tokens and decode panorama latents; one instance serves both.

    Args:
        folder: The base model's ``vae`` folder.
        device: Device the VAE is loaded onto.
    """

    def __init__(self, folder: Path, *, device: torch.device) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        self.vae = self.load(AutoencoderKLFlux2, folder, dtype=torch.float32, device=device)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (1, 3, H, W) pixels in [-1, 1] into normalized, patchified latents (1, 128, H/16, W/16)."""
        latents = patchify(self.vae.encode(x.to(self.device, torch.float32), return_dict=False)[0].mode())
        mean, deviation = self.statistics(latents)
        return (latents - mean) / deviation

    def raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Undo the normalization and the patching of panorama latents, ready for `decode`."""
        mean, deviation = self.statistics(latents)
        return unpatchify(latents * deviation + mean)

    def decode(self, latents: torch.Tensor, *, tiled: bool = False) -> torch.Tensor:
        """Decode raw latents into pixels in [-1, 1], whole or in overlapping tiles."""
        if tiled:
            return cast("torch.Tensor", self.vae.tiled_decode(latents, return_dict=False)[0])
        return cast("torch.Tensor", self.vae.decode(cast("torch.FloatTensor", latents), return_dict=False)[0])

    def statistics(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the token mean and standard deviation, shaped and typed like `like`.

        Raises:
            ValueError: The VAE has no running statistics.
        """
        mean, variance = self.vae.bn.running_mean, self.vae.bn.running_var
        if mean is None or variance is None:
            msg = "the autoencoder's running statistics are required"
            raise ValueError(msg)
        shape = (1, -1, 1, 1)
        return mean.view(shape).to(like), torch.sqrt(variance.view(shape) + self.vae.bn.eps).to(like)
