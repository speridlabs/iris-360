"""A stand-in for the Hugging Face Hub: downloads answered from local folders, and recorded."""

from __future__ import annotations

from typing import TYPE_CHECKING

import huggingface_hub

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

type Calls = list[tuple[str, str | None, list[str]]]


def fake_hub(monkeypatch: pytest.MonkeyPatch, snapshots: dict[str, Path]) -> Calls:
    """Answer ``snapshot_download`` from local folders, one per repository, and record each call."""
    calls: Calls = []

    def snapshot_download(repository: str, *, revision: str | None, allow_patterns: list[str]) -> str:
        calls.append((repository, revision, allow_patterns))
        return str(snapshots[repository])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls
