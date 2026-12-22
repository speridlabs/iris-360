"""The demo's examples: the requests of ``examples/presets.json`` and the panoramas made beforehand for them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Collection

PANORAMAS: Final = Path(__file__).resolve().parent / "panoramas"
"""The examples' panoramas, made beforehand with their own settings (``<name>.jpg`` at full size and
``<name>.thumb.jpg``); the Space ships them, a local copy of the code may not."""


@dataclass(frozen=True, slots=True)
class Example:
    """One example request of ``examples/presets.json``.

    Attributes:
        prompt: The caption.
        images: Photographs, relative to the examples folder.
        variant: The variant it runs with.
        seed: The seed it runs with.
        panorama: Its panorama made beforehand, in `PANORAMAS`, or None.
    """

    prompt: str
    images: tuple[str, ...]
    variant: str
    seed: int
    panorama: str | None = None

    def made(self) -> Path | None:
        """Return the full-size panorama made beforehand, when this copy of the demo has it."""
        found = PANORAMAS / self.panorama if self.panorama else None
        return found if found is not None and found.is_file() else None

    def thumbnail(self) -> Path | None:
        """Return the small picture of the panorama made beforehand, when this copy of the demo has it."""
        made = self.made()
        small = made.with_suffix(".thumb.jpg") if made is not None else None
        return small if small is not None and small.is_file() else None


def read_examples(path: Path, variants: Collection[str]) -> list[Example]:
    """Read the example requests and refuse one that names a variant or a photograph the Space does not have.

    Args:
        path: The examples file, ``examples/presets.json``.
        variants: The variants the page offers.

    Returns:
        The examples, in the order of the file.

    Raises:
        RuntimeError: An example is not runnable here.
    """
    examples = [
        Example(
            str(item["prompt"]),
            tuple(item.get("images", ())),
            str(item["variant"]),
            int(item["seed"]),
            item.get("panorama"),
        )
        for item in json.loads(path.read_text())
    ]
    for example in examples:
        missing = [image for image in example.images if not (path.parent / image).is_file()]
        if example.variant not in variants or missing:
            msg = f"example {example.prompt[:40]!r} names {example.variant!r} or misses {missing}"
            raise RuntimeError(msg)
    return examples
