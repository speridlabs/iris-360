"""A variant's capability record is read, checked against its recipe, and refused when malformed."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from iris360.capabilities import FILE, Capabilities
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.few_step import FewStep
from iris360.weights import BASE, BASE_REVISION
from tests.tiny import IMAGE_NODES, TEXT_NODES, TINY_BASE, TINY_DISTILLED, TINY_FAST, capabilities

if TYPE_CHECKING:
    from pathlib import Path


def written(folder: Path, record: object) -> Path:
    """Write a capability record into a variant folder and return the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FILE).write_text(json.dumps(record))
    return folder


def test_records_are_read_and_agree_with_their_recipes(tmp_path: Path) -> None:
    """Records are read and agree with their recipes."""
    for kind, recipe in (("base", TINY_BASE), ("distilled", TINY_DISTILLED), ("fast", TINY_FAST)):
        record = Capabilities.read(written(tmp_path / kind, capabilities(kind)))
        record.check(recipe)
        assert record.base_model == BASE
        assert record.max_references == 4
    fast = Capabilities.read(tmp_path / "fast").few_step
    assert fast is not None
    assert fast.nodes(1024, references=False) == tuple(TEXT_NODES)
    assert fast.nodes(1024, references=True) == tuple(IMAGE_NODES)
    with pytest.raises(InvalidRequestError, match="output widths 1024 only"):
        fast.nodes(3200, references=False)


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (None, "is missing"),
        ({"schema_version": "other"}, "is not a panorama-capabilities/1 record"),
        ({**capabilities("base"), "maximum_reference_images": "4"}, "photograph limit"),
        ({**capabilities("base"), "guidance_distillation": {"calls": 50}}, "steps and width"),
    ],
)
def test_malformed_records_are_refused(tmp_path: Path, record: dict[str, Any] | None, reason: str) -> None:
    """Malformed records are refused."""
    folder = tmp_path / "transformer"
    folder.mkdir()
    if record is not None:
        written(folder, record)
    with pytest.raises(IncompatibleWeightsError, match=reason):
        Capabilities.read(folder)


def test_a_record_that_disagrees_with_its_recipe_is_refused(tmp_path: Path) -> None:
    """A record that disagrees with its recipe is refused."""
    distilled = Capabilities.read(written(tmp_path / "d", capabilities("distilled")))
    with pytest.raises(IncompatibleWeightsError, match="distilled for"):
        distilled.check(replace(TINY_DISTILLED, view_mu={1024: 2.0}))
    limited = Capabilities.read(written(tmp_path / "l", {**capabilities("base"), "maximum_reference_images": 2}))
    with pytest.raises(IncompatibleWeightsError, match="up to 2 photographs"):
        limited.check(TINY_BASE)


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        ({"calls": 8, "schedule_steps": 1, "schedules": []}, "positive counts"),
        ({"calls": 8, "schedule_steps": 50, "schedules": []}, "no output width"),
        (
            {
                "calls": 2,
                "schedule_steps": 50,
                "schedules": [{"width": 1024, "text_nodes": [1, 2], "image_nodes": [0, 1]}],
            },
            "starting at call 0",
        ),
        (
            {
                "calls": 2,
                "schedule_steps": 50,
                "schedules": [{"width": 1024, "text_nodes": [0, 50], "image_nodes": [0, 1]}],
            },
            "schedule of 50",
        ),
    ],
)
def test_malformed_few_step_declarations_are_refused(block: dict[str, Any], reason: str) -> None:
    """Malformed few step declarations are refused."""
    with pytest.raises(IncompatibleWeightsError, match=reason):
        FewStep.read(block)


def test_weights_made_for_another_base_are_refused(tmp_path: Path) -> None:
    """Weights made for another base are refused."""
    record = Capabilities.read(written(tmp_path / "w", {**capabilities("base"), "base_revision": "0" * 40}))
    with pytest.raises(IncompatibleWeightsError, match=r"other frozen parts \(commit 0000"):
        record.check_base(BASE, BASE_REVISION)
    Capabilities.read(written(tmp_path / "ok", capabilities("distilled"))).check_base(BASE, BASE_REVISION)
