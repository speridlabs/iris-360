"""What the denoiser is conditioned on, and what it returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

TOKENS_RANK: Final = 3
"""Tokens are (batch, length, width)."""


@dataclass(frozen=True, slots=True)
class TextTokens:
    """Text conditioning.

    Attributes:
        embeds: Hidden states of three encoder layers, stacked: (1, 512, 3 * hidden size), bfloat16.
        ids: Their four-axis position ids: (1, 512, 4).
    """

    embeds: torch.Tensor
    ids: torch.Tensor

    def __post_init__(self) -> None:
        """Refuse malformed or non-finite conditioning."""
        if (
            self.embeds.ndim != TOKENS_RANK
            or self.embeds.shape[0] != 1
            or self.ids.shape != (*self.embeds.shape[:2], 4)
        ):
            msg = "text tokens are (1, L, D) with (1, L, 4) position ids"
            raise ValueError(msg)
        if not bool(self.embeds.isfinite().all()):
            msg = "the text conditioning is not finite"
            raise ValueError(msg)

    def to(self, device: torch.device) -> TextTokens:
        """Return the tokens on `device`, in bfloat16."""
        return TextTokens(self.embeds.to(device=device, dtype=torch.bfloat16), self.ids.to(device))


@dataclass(frozen=True, slots=True)
class ReferenceTokens:
    """Photograph conditioning.

    Attributes:
        tokens: Clean VAE tokens of every photograph, concatenated: (1, N, 128), bfloat16.
        ids: Their position ids, each photograph at its own time coordinate: (1, N, 4).
        shapes: (height, width) of each photograph in pixels.
        notes: What preparing the photographs changed, one entry per changed photograph.
    """

    tokens: torch.Tensor
    ids: torch.Tensor
    shapes: tuple[tuple[int, int], ...]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse malformed or non-finite conditioning."""
        if (
            self.tokens.ndim != TOKENS_RANK
            or self.tokens.shape[0] != 1
            or self.ids.shape != (*self.tokens.shape[:2], 4)
        ):
            msg = "photograph tokens are (1, L, D) with (1, L, 4) position ids"
            raise ValueError(msg)
        if not bool(self.tokens.isfinite().all()):
            msg = "the photograph conditioning is not finite"
            raise ValueError(msg)

    def to(self, device: torch.device) -> ReferenceTokens:
        """Return the tokens on `device`."""
        return ReferenceTokens(self.tokens.to(device), self.ids.to(device), self.shapes, self.notes)


@dataclass(frozen=True, slots=True)
class JointGuidance:
    """Joint guidance of a request with photographs.

    While sigma is at or above `floor`, a step predicts
    ``v(0, 0) + scale * (v(c, I) - v(0, 0)) + negative_scale * (v(c, I) - v(N, I))``; below it,
    ``v(c, I) + negative_scale * (v(c, I) - v(N, I))``. Here ``c`` is the caption, ``N`` the negative prompt,
    ``I`` the photographs and ``0`` their absence.

    Attributes:
        empty: The encoded empty text.
        scale: Joint scale.
        negative_scale: Scale of the negative term.
        floor: Sigma at and above which joint guidance runs; None runs it at every step.
    """

    empty: TextTokens
    scale: float
    negative_scale: float
    floor: float | None

    def __post_init__(self) -> None:
        """Refuse scales below 1 and floors outside [0, 1)."""
        if self.scale < 1 or self.negative_scale < 1:
            msg = "guidance scales start at 1"
            raise ValueError(msg)
        if self.floor is not None and not 0 <= self.floor < 1:
            msg = "the sigma floor of joint guidance is in [0, 1)"
            raise ValueError(msg)

    def to(self, device: torch.device) -> JointGuidance:
        """Return the guidance with its tokens on `device`."""
        return JointGuidance(self.empty.to(device), self.scale, self.negative_scale, self.floor)


@dataclass(frozen=True, slots=True)
class Conditioning:
    """Everything one request conditions the denoiser on.

    Attributes:
        text: The encoded caption.
        negative: The encoded negative prompt, or None.
        references: The encoded photographs, or None.
        cfg: Text guidance scale against `negative` (or the empty text); 1 is one conditional forward a step.
        joint: Joint guidance of a request with photographs, or None.
    """

    text: TextTokens
    negative: TextTokens | None
    references: ReferenceTokens | None
    cfg: float
    joint: JointGuidance | None = None

    def __post_init__(self) -> None:
        """Refuse a scale below 1 and joint guidance without photographs."""
        if self.cfg < 1:
            msg = "guidance scales start at 1 (1 is off)"
            raise ValueError(msg)
        if self.joint is not None and self.references is None:
            msg = "joint guidance needs photographs"
            raise ValueError(msg)

    def to(self, device: torch.device) -> Conditioning:
        """Return the conditioning with every tensor on `device`."""
        return Conditioning(
            self.text.to(device),
            self.negative.to(device) if self.negative is not None else None,
            self.references.to(device) if self.references is not None else None,
            self.cfg,
            self.joint.to(device) if self.joint is not None else None,
        )


@dataclass(frozen=True, slots=True)
class Latents:
    """Denoised target tokens.

    Attributes:
        tokens: (1, T, 128) tokens of the panorama canvas.
        width: Output width they belong to.
    """

    tokens: torch.Tensor
    width: int

    def to(self, device: torch.device) -> Latents:
        """Return the latents on `device`."""
        return Latents(self.tokens.to(device), self.width)
