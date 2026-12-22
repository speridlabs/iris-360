"""Planning where the weights live on a card: the fastest placement whose peak memory fits the requests it serves.

The working sets were measured on the release package and weights on December 18, 2026 (H100, RTX 5090, RTX 4090,
RTX 3090 and RTX 5080; ``torch.cuda.max_memory_allocated`` per request), as GiB above the stored bytes of the weights
on the card at that moment. The three variants share one architecture, so they share one profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from iris360.errors import InvalidRequestError

if TYPE_CHECKING:
    from collections.abc import Sequence

GIB: Final = 2**30

type Residence = Literal["gpu", "parked", "host", "offload"]
"""Where the weights live: all on the card; the text encoder in pinned host memory, copied to the card for each
request; the text encoder in host memory (or on the device ``text_encoder_device`` names), running there; every
component in pinned host memory, one on the card at a time. With the prompt enhancer, the text encoder writes on the
card in every residence: in ``host`` it is copied there for the rewrite while the transformer steps out to host
memory."""

RESIDENCES: Final[tuple[Residence, ...]] = ("gpu", "parked", "host", "offload")

PLACEMENTS: Final[tuple[tuple[Residence, bool], ...]] = (
    ("gpu", False),
    ("parked", False),
    ("gpu", True),
    ("parked", True),
    ("host", False),
    ("host", True),
    ("offload", False),
    ("offload", True),
)
"""Every placement as (residence, tiled decode), fastest first. The whole decode comes before the tiled one because
tiles can show on smooth skies."""

DESCRIPTIONS: Final[dict[Residence, str]] = {
    "gpu": "everything on the card",
    "parked": "text encoder parked in host memory",
    "host": "text encoder in host memory",
    "offload": "every component offloaded to host memory",
}

REWRITE_GIB: Final = 0.6
"""The prompt enhancer's working set while it writes, above its language model's weights and widest 8-bit weight.

Measured on a B300 on December 18, 2026, for rewrites of 187 to 230 words: at most 0.48 GiB above the full-precision
language model on the card and 1.48 GiB above the 8-bit one, of which 1.16 GiB is its output head widened to bfloat16
(`Weights.writer_widening`); and, with the text encoder in host memory and the transformer stepped out, a card peak of
10.09 GiB over 8.37 GiB of autoencoder and 8-bit language model with an earlier enhancer that could write twice,
and 10.08 GiB with one call (the caption's encoding included), so 0.56 GiB above the widened head."""

CARD_SIZES: Final = (8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 141, 180)
"""Memory of common cards in GB, to name the smallest card a need fits."""

USABLE: Final = 0.96
"""Share of a card's nominal memory a process can allocate (RTX 5080 16 GB: 15.47 GiB; RTX 4090 24 GB: 23.52 GiB)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Weights:
    """GiB of the stored weights of each component.

    Attributes:
        transformer: The variant's transformer.
        vae: The autoencoder.
        encoder: The text encoder, cut after its deepest read layer.
        widening: The largest 8-bit weight widened to bfloat16, which a layer of 8-bit weights holds while it
            computes (`iris360.int8`); 0 for bfloat16 weights.
        writer: What the prompt enhancer adds to the text encoder: the language model's later layers, final norm and
            output head; 0 without the enhancer.
        writer_widening: The largest 8-bit weight of the whole language model widened to bfloat16 (its output head);
            0 for bfloat16 weights or without the enhancer.
    """

    transformer: float
    vae: float
    encoder: float
    widening: float = 0.0
    writer: float = 0.0
    writer_widening: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryProfile:
    """GiB each phase of a request needs above the weights on the card.

    Attributes:
        denoise: Transformer working set for a prompt alone, per output width.
        photograph: What each photograph adds to it (its tokens do not depend on the output width).
        encode: Text encoder working set.
        decode: Whole VAE decode per output width.
        tiled_decode: Tiled VAE decode, at any width.
        margin: What a card holds beyond the allocated peak: the CUDA context and the allocator's cache.
        rewrite: The prompt enhancer's working set while its language model writes (key-value cache, activations).
    """

    denoise: dict[int, float]
    photograph: float
    encode: float
    decode: dict[int, float]
    tiled_decode: float
    margin: float
    rewrite: float

    def denoise_set(self, width: int, photographs: int) -> float:
        """GiB the denoiser needs at `width` with `photographs` (the nearest measured width at or above it)."""
        return at_width(self.denoise, width) + photographs * self.photograph

    def decode_set(self, width: int, *, tiled: bool) -> float:
        """GiB the decode needs at `width`, whole or tiled."""
        return self.tiled_decode if tiled else at_width(self.decode, width)


DEV_MEMORY: Final = MemoryProfile(
    denoise={3200: 3.39},
    photograph=0.68,
    encode=0.19,
    decode={3200: 27.37},
    tiled_decode=3.98,
    margin=0.8,
    rewrite=REWRITE_GIB,
)
"""The measured working sets of the Dev models.

- ``denoise`` at 3200: a prompt with every component offloaded peaked at 20.30 GiB on an RTX 4090, 16.91 of them the
  transformer.
- ``photograph``: a prompt with four photographs ran out of memory on the RTX 4090 and RTX 3090 above 23.15 GiB,
  with the transformer and autoencoder (17.07 GiB) on the card: (23.15 - 17.07 - 3.39) / 4 = 0.67, rounded up.
- ``encode``: the text encoder parked on an RTX 5090 peaked at 28.12 GiB with 27.93 GiB of weights on the card.
- ``decode``: the whole decode at 3200 took 27.37 GiB on an H100 (everything on the card: 55.29 GiB allocated over
  27.93 GiB of weights; the card showed 60.4 to 60.9 GiB). Squeezed, it has run in 21.5 GiB (an RTX 5090, 0.3 GiB
  from that card's limit), so the plan takes the larger figure: a placement keeps its room when the card is shared.
- ``tiled_decode``: with the text encoder on the processor, a prompt peaked at 21.05 GiB on an RTX 4090 in the
  tiled decode, over 17.07 GiB of weights.
- ``margin``: what a card holds beyond the allocated peak (the CUDA context, about 0.45 GiB, and the allocator's
  cache). 0.8 fits every measured run: the RTX 5090 above finished with 1.0 GiB of its card free, and the RTX 4090 ran
  out of memory 0.4 GiB short.
"""


def at_width(measured: dict[int, float], width: int) -> float:
    """Return the value measured at the smallest width at or above `width` (the largest one beyond them)."""
    larger = [known for known in sorted(measured) if known >= width]
    return measured[larger[0] if larger else max(measured)]


def describe(residence: Residence, *, tiled: bool) -> str:
    """Name a placement in words, such as ``"text encoder in host memory, tiled decode"``."""
    return DESCRIPTIONS[residence] + (", tiled decode" if tiled else ", whole decode")


def card_for(need: float) -> int:
    """Name the smallest common card, in GB, whose usable memory holds `need` GiB (the largest beyond them)."""
    return next((size for size in CARD_SIZES if size * USABLE >= need), CARD_SIZES[-1])


@dataclass(frozen=True, slots=True)
class Planner:
    """Price placements of a model's weights for requests, from the weights' sizes and the measured working sets.

    Args:
        weights: GiB of the stored weights.
        profile: The measured working sets.
    """

    weights: Weights
    profile: MemoryProfile

    def need(self, residence: Residence, *, tiled: bool, width: int, photographs: int) -> float:
        """GiB of the card one request needs at its peak in a placement.

        Args:
            residence: Where the weights live.
            tiled: Whether the decode is tiled.
            width: Output width.
            photographs: Photographs of the request.

        Returns:
            The weights on the card at the heaviest phase, its working set and the margin.
        """
        w, p = self.weights, self.profile
        denoise, decode = p.denoise_set(width, photographs) + w.widening, p.decode_set(width, tiled=tiled)
        encode, resident, encoder = p.encode + w.widening, w.transformer + w.vae, w.encoder + w.writer
        rewrite = p.rewrite + w.writer_widening if w.writer else 0.0
        # In "host" the rewrite runs on the card with the transformer stepped out: autoencoder and language model; the
        # rewritten caption is encoded there too, before the language model leaves the card.
        swapped = w.vae + encoder + max(rewrite, encode) if w.writer else 0.0
        peaks = {
            "gpu": resident + encoder + max(denoise, encode, decode, rewrite),
            "parked": max(resident + encoder + max(encode, rewrite), resident + max(denoise, decode)),
            "host": max(resident + max(denoise, decode), swapped),
            "offload": max(w.transformer + denoise, encoder + max(encode, rewrite), w.vae + decode),
        }
        return peaks[residence] + p.margin

    def cheapest(
        self, *, width: int, photographs: int, residences: tuple[Residence, ...] = RESIDENCES
    ) -> tuple[float, str]:
        """Return the GiB of the cheapest allowed placement for a request, and the placement in words."""
        return min(
            (self.need(residence, tiled=tiled, width=width, photographs=photographs), describe(residence, tiled=tiled))
            for residence, tiled in PLACEMENTS
            if residence in residences
        )

    def smallest(self, *, width: int, photographs: int, residences: tuple[Residence, ...] = RESIDENCES) -> float:
        """GiB of the cheapest allowed placement for a request."""
        return self.cheapest(width=width, photographs=photographs, residences=residences)[0]

    def plan(
        self, total: float, *, width: int, photographs: int, residences: tuple[Residence, ...] = RESIDENCES
    ) -> MemoryPlan:
        """Choose the fastest placement for the heaviest request that fits; else the fastest for a prompt alone.

        Args:
            total: GiB of the card.
            width: Largest output width the model serves.
            photographs: Most photographs a request may carry.
            residences: The residences allowed (all, unless the text encoder's device was given).

        Returns:
            The chosen placement and the most photographs a request may carry in it.

        Raises:
            InvalidRequestError: Not even a prompt alone fits; the message names the card it needs.
        """
        allowed = [(residence, tiled) for residence, tiled in PLACEMENTS if residence in residences]
        for carried in (photographs, 0):
            for residence, tiled in allowed:
                if self.need(residence, tiled=tiled, width=width, photographs=carried) <= total:
                    return self.priced(residence, tiled=tiled, total=total, width=width, limit=photographs)
        raise InvalidRequestError(self.refusal(total, width=width, photographs=photographs, residences=residences))

    def priced(self, residence: Residence, *, tiled: bool, total: float, width: int, limit: int) -> MemoryPlan:
        """Price one placement on a card: the most photographs it carries and what the heaviest of them needs.

        Args:
            residence: Where the weights live.
            tiled: Whether the decode is tiled.
            total: GiB of the card.
            width: Largest output width the model serves.
            limit: Most photographs a request may carry.

        Returns:
            The placement as a plan; when not even a prompt alone fits, it carries no photographs and every request
            is refused.
        """
        fits = self.most(residence, tiled=tiled, total=total, width=width, limit=limit)
        needed = self.need(residence, tiled=tiled, width=width, photographs=fits)
        return MemoryPlan(residence, tiled, round(needed, 2), round(total, 2), fits, limit, width, self)

    def most(self, residence: Residence, *, tiled: bool, total: float, width: int, limit: int) -> int:
        """The most photographs, up to `limit`, a request may carry in a placement on a card of `total` GiB."""
        fitting = [
            count
            for count in range(limit + 1)
            if self.need(residence, tiled=tiled, width=width, photographs=count) <= total
        ]
        return max(fitting, default=0)

    def refusal(self, total: float, *, width: int, photographs: int, residences: tuple[Residence, ...]) -> str:
        """Say what a card too small for any allowed placement needs instead, naming the placement behind each need."""
        alone, light = self.cheapest(width=width, photographs=0, residences=residences)
        full, heavy = self.cheapest(width=width, photographs=photographs, residences=residences)
        message = (
            f"this card has {total:.1f} GiB; a prompt alone needs {alone:.1f} GiB ({light}; a {card_for(alone)} GB "
            f"card) and a prompt with {photographs} photographs {full:.1f} GiB ({heavy}; a {card_for(full)} GB card)"
        )
        if residences != RESIDENCES and self.smallest(width=width, photographs=0) <= total:
            message += ': leave text_encoder_device unset and device="auto" places it'
        return message


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """A placement chosen by `Planner.plan`.

    Attributes:
        residence: Where the weights live.
        tiled: Whether the decode is tiled.
        needed: GiB the heaviest request it takes needs at its peak.
        total: GiB of the card.
        photographs: The most photographs a request may carry.
        limit: The most photographs the model takes.
        width: The largest output width the model serves.
        planner: The planner that priced it, to price each request.
    """

    residence: Residence
    tiled: bool
    needed: float
    total: float
    photographs: int
    limit: int
    width: int
    planner: Planner

    def moved(self, residence: Residence | None = None, *, tiled: bool | None = None) -> MemoryPlan:
        """Price the placement a hand-set control moved the model to, on the same card.

        Args:
            residence: The new residence; None keeps this one.
            tiled: Whether the decode is now tiled; None keeps this one.

        Returns:
            The new plan.
        """
        return self.planner.priced(
            self.residence if residence is None else residence,
            tiled=self.tiled if tiled is None else tiled,
            total=self.total,
            width=self.width,
            limit=self.limit,
        )

    def describe(self) -> str:
        """Name the placement in words, such as ``"text encoder in host memory, tiled decode"``."""
        return describe(self.residence, tiled=self.tiled)

    def check(self, photographs: int, width: int) -> None:
        """Refuse, before any work, a request the card cannot hold in this placement.

        Args:
            photographs: Photographs of the request.
            width: Output width.

        Raises:
            InvalidRequestError: The request needs more than the card has; the message says what fits.
        """
        need = self.planner.need(self.residence, tiled=self.tiled, width=width, photographs=photographs)
        if need <= self.total:
            return
        fits = self.planner.most(self.residence, tiled=self.tiled, total=self.total, width=width, limit=photographs)
        smallest = self.planner.smallest(width=width, photographs=photographs)
        msg = (
            f"a request with {photographs} photographs needs {need:.1f} GiB in this placement ({self.describe()}) "
            f"and this card has {self.total:.1f} GiB: send at most {fits} photographs here, or use a "
            f"{card_for(smallest)} GB card. These needs were measured without compile()."
        )
        raise InvalidRequestError(msg)

    def reason(self, card: str) -> str:
        """Say why this placement was chosen on `card`, in one line."""
        heaviest = f"a prompt with {self.photographs} photographs" if self.photographs else "a prompt alone"
        reason = (
            f"{self.describe()}: the fastest placement that fits {card} ({self.total:.1f} GiB); {heaviest} needs "
            f"{self.needed:.1f} GiB"
        )
        if self.photographs < self.limit:
            reason += f", and requests with more than {self.photographs} photographs are refused on this card"
        return reason


def fit_together(planners: Sequence[Planner], total: float, *, width: int, photographs: int) -> bool:
    """Whether models that share one text encoder and autoencoder all fit on one card with everything on it.

    The first model's need with everything on the card and the whole decode, for the heaviest request, plus every
    other model's transformer: what a page that keeps several variants loaded (the demo) needs.

    Args:
        planners: Each model's planner, the one that prices the shared parts first.
        total: GiB of the card.
        width: Output width.
        photographs: Most photographs a request may carry.

    Returns:
        Whether they fit.

    Example:
        >>> fit_together([], 16.0, width=3200, photographs=4)
        False
    """
    if not planners:
        return False
    first, *others = planners
    need = first.need("gpu", tiled=False, width=width, photographs=photographs)
    return need + sum(planner.weights.transformer for planner in others) <= total


def plan_memory(total: float, weights: Weights, profile: MemoryProfile, *, width: int, photographs: int) -> MemoryPlan:
    """Choose the fastest placement for a card; `Planner.plan` with every residence allowed.

    Args:
        total: GiB of the card.
        weights: GiB of the stored weights.
        profile: Measured working sets.
        width: Largest output width the model serves.
        photographs: Most photographs a request may carry.

    Returns:
        The chosen placement.

    Raises:
        InvalidRequestError: Not even a prompt alone fits.

    Example:
        >>> sizes = Weights(transformer=16.91, vae=0.157, encoder=10.86)
        >>> plan_memory(23.5, sizes, DEV_MEMORY, width=3200, photographs=4).describe()
        'text encoder in host memory, tiled decode'
    """
    return Planner(weights, profile).plan(total, width=width, photographs=photographs)
