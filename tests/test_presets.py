"""Presets name a model and its placement, and refuse combinations that cannot load."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from iris360.model import DevBase, DevFast
from iris360.presets import APPLE_SILICON, FASTEST, LOWEST_MEMORY, PRESETS, QUALITY, load

if TYPE_CHECKING:
    from pathlib import Path


def test_every_preset_is_named_and_described() -> None:
    """Every preset is named and described."""
    assert list(PRESETS) == ["quality", "fastest", "lowest-memory", "apple-silicon"]
    assert all(preset.summary.endswith(".") for preset in PRESETS.values())
    assert (QUALITY.model, FASTEST.model, LOWEST_MEMORY.model, APPLE_SILICON.model) == (
        "dev-distilled",
        "dev-fast",
        "dev-fast",
        "dev-fast",
    )
    assert FASTEST.compile
    assert FASTEST.precision == "bf16"
    assert not LOWEST_MEMORY.compile
    assert LOWEST_MEMORY.offload
    assert LOWEST_MEMORY.tiled_decode
    assert APPLE_SILICON.device == "mps"


@pytest.mark.parametrize(
    ("changes", "rule"),
    [
        ({"model": "dev-nonexistent"}, "unknown model"),
        ({"device": "auto"}, "CUDA card"),
        ({"text_encoder_device": "cpu"}, "leave text_encoder_device unset"),
        ({"compile": True}, "compile needs the full-precision weights"),
        ({"compile": True, "precision": "int8", "offload": False}, "compile needs the full-precision weights"),
    ],
)
def test_presets_that_cannot_load_are_refused(changes: dict[str, Any], rule: str) -> None:
    """Presets that cannot load are refused."""
    with pytest.raises(ValueError, match=rule):
        replace(LOWEST_MEMORY, **changes)


def test_base_compiles_on_its_default_weights() -> None:
    """The base variant has no 8-bit weights, so its automatic precision compiles."""
    assert replace(FASTEST, model="dev-base", precision="auto").compile


def test_a_derived_preset_loads_and_applies_its_settings(repository: Path) -> None:
    """A derived preset loads and applies its settings."""
    preset = replace(QUALITY, model="dev-base", device="cpu", tiled_decode=True)
    model = preset.load(repository)
    assert isinstance(model, DevBase)
    assert model.decoder.tiled
    assert model.precision.stored == "bf16"


def test_presets_are_found_by_name() -> None:
    """Presets are found by name."""
    with pytest.raises(ValueError, match="unknown preset"):
        load("slowest")
    assert PRESETS["fastest"] is FASTEST
    assert FASTEST.model == DevFast.NAME
