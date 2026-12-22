"""The memory plan agrees with the runs measured on real cards: what ran fits, what ran out of memory is refused."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from iris360.errors import InvalidRequestError
from iris360.model import residency
from iris360.model.memory import DEV_MEMORY, GIB, Planner, Weights, card_for, fit_together, plan_memory

if TYPE_CHECKING:
    from iris360.model.memory import Residence

WEIGHTS = Weights(transformer=16.91, vae=0.157, encoder=10.86)
"""GiB of the release weights: the transformer of a variant, the autoencoder and the cut text encoder."""

PLANNER = Planner(WEIGHTS, DEV_MEMORY)

RAN: list[tuple[float, Residence, bool, int]] = [
    (23.52, "host", True, 0),  # RTX 4090: a prompt, text encoder on the processor, tiled decode
    (23.56, "host", True, 0),  # RTX 3090: the same
    (23.52, "offload", True, 0),  # RTX 4090: a prompt, every component offloaded, tiled decode
    (31.36, "parked", True, 4),  # RTX 5090: a prompt and four photographs, the automatic placement
    (79.18, "gpu", False, 4),  # H100: the same
]
"""Requests measured to complete: (GiB of the card, residence, tiled decode, photographs)."""

FAILED: list[tuple[float, Residence, bool, int]] = [
    (23.52, "host", True, 4),  # RTX 4090: out of memory
    (23.56, "host", True, 4),  # RTX 3090: out of memory
    (23.52, "offload", True, 4),  # RTX 4090: out of memory
    (15.47, "host", True, 0),  # RTX 5080: out of memory while loading
    (15.47, "offload", True, 0),  # RTX 5080: out of memory on a prompt
]
"""Requests measured to run out of card memory."""


@pytest.mark.parametrize(("card", "residence", "tiled", "photographs"), RAN)
def test_every_measured_run_fits_its_card(card: float, residence: Residence, tiled: bool, photographs: int) -> None:
    """Every measured run fits its card."""
    assert PLANNER.need(residence, tiled=tiled, width=3200, photographs=photographs) <= card


@pytest.mark.parametrize(("card", "residence", "tiled", "photographs"), FAILED)
def test_every_measured_failure_is_priced_above_its_card(
    card: float, residence: Residence, tiled: bool, photographs: int
) -> None:
    """Every measured failure is priced above its card."""
    assert PLANNER.need(residence, tiled=tiled, width=3200, photographs=photographs) > card


@pytest.mark.parametrize(
    ("card", "residence", "tiled", "photographs"),
    [
        (139.8, "gpu", False, 4),
        (79.2, "gpu", False, 4),
        (47.4, "parked", False, 4),
        (44.4, "gpu", True, 4),
        (31.36, "parked", True, 4),
        (23.52, "host", True, 3),
    ],
)
def test_the_fastest_placement_that_fits_is_chosen(
    card: float, residence: Residence, tiled: bool, photographs: int
) -> None:
    """The fastest placement that fits is chosen, for every photograph when it can, else for a prompt alone."""
    plan = plan_memory(card, WEIGHTS, DEV_MEMORY, width=3200, photographs=4)
    assert (plan.residence, plan.tiled, plan.photographs) == (residence, tiled, photographs)
    assert plan.needed <= plan.total == card


WEIGHTS8 = Weights(transformer=8.55, vae=0.157, encoder=6.01, widening=0.28)
"""GiB of the 8-bit weights: transformer, autoencoder, cut text encoder, and the widest 8-bit weight in bfloat16."""

PLANNER8 = Planner(WEIGHTS8, DEV_MEMORY)

RAN8: list[tuple[float, Residence, bool, int]] = [
    (79.18, "gpu", False, 4),  # H100
    (23.52, "gpu", True, 4),  # RTX 4090
    (23.56, "gpu", True, 4),  # RTX 3090
    (15.47, "host", True, 0),  # RTX 5080: a prompt, text encoder on the processor
]
"""Requests of 8-bit weights measured to complete: (GiB of the card, residence, tiled decode, photographs)."""


@pytest.mark.parametrize(("card", "residence", "tiled", "photographs"), RAN8)
def test_every_measured_8_bit_run_fits_and_is_the_placement_chosen(
    card: float, residence: Residence, tiled: bool, photographs: int
) -> None:
    """Every measured run of 8-bit weights fits its card, and the planner chooses that placement."""
    assert PLANNER8.need(residence, tiled=tiled, width=3200, photographs=photographs) <= card
    plan = PLANNER8.plan(card, width=3200, photographs=4)
    assert (plan.residence, plan.tiled) == (residence, tiled)


def test_a_whole_decode_that_ran_squeezed_is_not_planned() -> None:
    """The RTX 5090 decoded 8-bit requests whole 0.3 GiB from its limit; the plan tiles the decode, as on 24 GB."""
    assert PLANNER8.need("parked", tiled=False, width=3200, photographs=4) > 31.36  # the whole decode at its peak
    plan = PLANNER8.plan(31.36, width=3200, photographs=4)
    assert (plan.residence, plan.tiled, plan.photographs) == ("gpu", True, 4)


def test_four_photographs_with_8_bit_weights_on_a_16_gb_card_are_priced_above_it() -> None:
    """Four photographs with 8-bit weights on a 16 GB card are priced above it, as they ran out of memory."""
    assert PLANNER8.need("host", tiled=True, width=3200, photographs=4) > 15.47  # RTX 5080
    assert PLANNER8.plan(15.47, width=3200, photographs=4).photographs < 4


def test_a_card_too_small_for_a_prompt_names_the_cards_that_fit() -> None:
    """A card too small for a prompt names the cards that fit."""
    offloaded = r"every component offloaded to host memory, tiled decode"
    with pytest.raises(InvalidRequestError, match=rf"prompt alone needs 21.1 GiB \({offloaded}; a 24 GB card\)"):
        PLANNER.plan(15.47, width=3200, photographs=4)
    with pytest.raises(InvalidRequestError, match=r"needs 21.8 GiB \(text encoder in host memory, tiled decode; a 24"):
        PLANNER.plan(15.47, width=3200, photographs=4, residences=("host",))


def test_a_given_text_encoder_device_keeps_the_rest_planned() -> None:
    """A given text encoder device keeps the rest planned: the decode is tiled by itself where it must be."""
    plan = PLANNER.plan(31.36, width=3200, photographs=4, residences=("host",))
    assert (plan.residence, plan.tiled, plan.photographs) == ("host", True, 4)
    with pytest.raises(InvalidRequestError, match="leave text_encoder_device unset"):
        PLANNER.plan(23.52, width=3200, photographs=4, residences=("gpu",))


def test_a_request_the_card_cannot_hold_is_refused_with_what_fits() -> None:
    """A request the card cannot hold is refused with what fits."""
    plan = PLANNER.plan(23.52, width=3200, photographs=4)
    plan.check(3, 3200)
    with pytest.raises(
        InvalidRequestError, match=r"send at most 3 photographs here, or use a 32 GB card\. These needs"
    ):
        plan.check(4, 3200)
    assert "requests with more than 3 photographs are refused" in plan.reason("RTX 4090")


def test_a_placement_moved_by_hand_is_priced_again() -> None:
    """A placement moved by hand is priced again."""
    plan = PLANNER.plan(23.52, width=3200, photographs=4)
    whole = plan.moved(tiled=False)
    assert (whole.residence, whole.tiled, whole.photographs) == ("host", False, 0)
    with pytest.raises(InvalidRequestError, match="whole decode"):
        whole.check(0, 3200)
    assert plan.moved("offload").residence == "offload"


def test_photographs_and_a_whole_decode_need_more() -> None:
    """Photographs and a whole decode need more."""
    assert DEV_MEMORY.denoise_set(3200, 0) < DEV_MEMORY.denoise_set(3200, 4)
    assert DEV_MEMORY.decode_set(3200, tiled=True) < DEV_MEMORY.decode_set(3200, tiled=False)


def test_needs_are_named_by_the_smallest_card_that_holds_them() -> None:
    """Needs are named by the smallest card that holds them."""
    assert [card_for(need) for need in (15.0, 21.6, 24.3, 45.7, 500.0)] == [16, 24, 32, 48, 180]


def test_pinning_is_refused_where_the_host_memory_would_run_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pinning is refused where the host memory would run out, and allowed where it is unknown."""
    monkeypatch.setattr(residency, "host_memory", lambda: int(28.9 * GIB))
    assert not residency.can_pin(int(27.9 * GIB))
    monkeypatch.setattr(residency, "host_memory", lambda: int(56.8 * GIB))
    assert residency.can_pin(int(27.9 * GIB))
    monkeypatch.setattr(residency, "host_memory", lambda: None)
    assert residency.can_pin(int(27.9 * GIB))


def test_the_host_memory_is_read() -> None:
    """The host memory is read where the machine reports it."""
    memory = residency.host_memory()
    assert memory is None or memory > 0


WEIGHTS8_ENHANCER = replace(WEIGHTS8, writer=2.198, writer_widening=1.159)
"""The 8-bit weights with the prompt enhancer: the whole language model holds 2.20 GiB more than the cut one (measured
on a B300), and its output head widened to bfloat16 takes 1.16 GiB (read from the shard headers)."""

PLANNER8E = Planner(WEIGHTS8_ENHANCER, DEV_MEMORY)


def test_the_rewrite_with_the_transformer_stepped_out_is_priced_at_its_measured_peak() -> None:
    """The rewrite in host memory's placement is priced at least at the card's peak measured on a B300 (10.09 GiB)."""
    w = WEIGHTS8_ENHANCER
    assert w.vae + w.encoder + w.writer + w.writer_widening + DEV_MEMORY.rewrite >= 10.09
    assert PLANNER8E.need("host", tiled=True, width=3200, photographs=0) == PLANNER8.need(
        "host", tiled=True, width=3200, photographs=0
    )


@pytest.mark.parametrize(
    ("card", "residence", "tiled", "photographs"),
    [
        (79.18, "gpu", False, 4),  # H100: the language model on the card
        (31.36, "gpu", True, 4),  # RTX 5090: as without the enhancer
        (23.52, "parked", True, 4),  # RTX 4090: the text encoder parks, so the language model fits beside the rest
        (15.47, "host", True, 3),  # RTX 5080: the rewrite borrows the card, the transformer stepping out
    ],
)
def test_the_enhancer_is_planned_on_every_card(
    card: float, residence: Residence, tiled: bool, photographs: int
) -> None:
    """With the prompt enhancer each card keeps a placement: the rewrite is priced where it runs."""
    plan = PLANNER8E.plan(card, width=3200, photographs=4)
    assert (plan.residence, plan.tiled, plan.photographs) == (residence, tiled, photographs)


def test_two_variants_sharing_their_parts_fit_together_only_on_a_card_that_holds_both_transformers() -> None:
    """The demo keeps two variants loaded only where the first one's heaviest plan and the second transformer fit."""
    alone = PLANNER8E.need("gpu", tiled=False, width=3200, photographs=4)
    both = alone + PLANNER8E.weights.transformer
    assert not fit_together([PLANNER8E, PLANNER8E], 15.47, width=3200, photographs=4)
    assert not fit_together([PLANNER8E, PLANNER8E], both - 0.01, width=3200, photographs=4)
    assert fit_together([PLANNER8E, PLANNER8E], both, width=3200, photographs=4)
    assert fit_together([PLANNER8E], alone, width=3200, photographs=4)
