"""Token geometry of panoramas: patching, packing and position ids.

The panorama canvas is the target width plus a 32-pixel overlap at the wrap seam, at 16 pixels per token. The
patching, packing and position ids are adapted from the FLUX.2 pipelines of diffusers (Copyright 2025 Black Forest
Labs and The HuggingFace Team, Apache License 2.0) and reproduce them bit for bit (``tests/test_parity.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

TOKEN_PIXELS: Final = 16
"""Pixels per token side (VAE scale 8 times patch size 2)."""

CHANNELS: Final = 128
"""Channels of a packed latent token."""

OVERLAP: Final = 32
"""Pixels the canvas extends past the wrap seam; blended back when decoding."""

TIME_STRIDE: Final = 10
"""Time coordinate between consecutive photographs: the i-th photograph has time 10 (i + 1)."""


def grid(width: int) -> tuple[int, int]:
    """Return the token rows and columns of a panorama of the given width."""
    return (width // 2) // TOKEN_PIXELS, (width + OVERLAP) // TOKEN_PIXELS


def patchify(latents: torch.Tensor) -> torch.Tensor:
    """Fold 2 x 2 VAE latents into channels: (B, C, H, W) to (B, 4C, H/2, W/2)."""
    batch, channels, height, width = latents.shape
    folded = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    return folded.permute(0, 1, 3, 5, 2, 4).reshape(batch, channels * 4, height // 2, width // 2)


def unpatchify(latents: torch.Tensor) -> torch.Tensor:
    """Invert `patchify`: (B, 4C, H, W) to (B, C, 2H, 2W)."""
    batch, channels, height, width = latents.shape
    folded = latents.reshape(batch, channels // 4, 2, 2, height, width)
    return folded.permute(0, 1, 4, 2, 5, 3).reshape(batch, channels // 4, height * 2, width * 2)


def pack(latents: torch.Tensor) -> torch.Tensor:
    """Flatten a latent grid into a token sequence: (B, C, H, W) to (B, H*W, C)."""
    batch, channels, height, width = latents.shape
    return latents.reshape(batch, channels, height * width).permute(0, 2, 1)


def unpack(tokens: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """Invert `pack` for a grid of the given rows and columns."""
    return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, rows, columns)


def latent_ids(rows: int, columns: int) -> torch.Tensor:
    """Return the (time, row, column, layer) position ids of the target tokens: (1, rows * columns, 4)."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(rows), torch.arange(columns), torch.arange(1))[None]


def text_ids(length: int) -> torch.Tensor:
    """Return the position ids of a text sequence: (1, length, 4)."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length))[None]


def reference_ids(shapes: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Return the position ids of photograph tokens, each photograph at its own time coordinate.

    Args:
        shapes: Token rows and columns of each photograph, in request order.

    Returns:
        The ids of every photograph's tokens, concatenated: (1, sum of rows * columns, 4).
    """
    ids: list[torch.Tensor] = []
    for index, (rows, columns) in enumerate(shapes):
        time = torch.tensor([TIME_STRIDE + TIME_STRIDE * index])
        ids.append(torch.cartesian_prod(time, torch.arange(rows), torch.arange(columns), torch.arange(1)))
    return torch.cat(ids)[None]
