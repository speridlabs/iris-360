"""The demo's pipelines: every variant in memory where the card holds them all, one at a time where it does not."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(slots=True)
class Pipelines[P]:
    """The pipelines in memory, and how to bring in one that is not.

    A ZeroGPU card and a local card that holds every variant keep them all loaded, and nothing is ever loaded again.
    A smaller local card holds one variant at a time: a request for another one loads it in place of the one in
    memory, so every variant stays usable there at the price of a reload when the visitor switches.

    Attributes:
        loaded: The pipelines in memory, by variant.
        load: Loads one variant alone, placed for the card.
        note: What the page says about the card, or "".

    Example:
        >>> pipelines = Pipelines({"fast": "fast in memory"}, load=lambda variant: f"{variant} loaded")
        >>> pipelines.get("fast"), pipelines.get("dev"), sorted(pipelines.loaded)
        ('fast in memory', 'dev loaded', ['dev'])
    """

    loaded: dict[str, P]
    load: Callable[[str], P]
    note: str = ""

    def get(self, variant: str) -> P:
        """Return a variant's pipeline, loading it in place of the ones in memory when it is not there.

        Args:
            variant: Name of the variant.

        Returns:
            The variant's pipeline, in memory.
        """
        if variant not in self.loaded:
            self.loaded.clear()
            release()
            self.loaded[variant] = self.load(variant)
        return self.loaded[variant]


def release() -> None:
    """Give back the memory of pipelines nothing refers to any more, on the host and on the card."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
