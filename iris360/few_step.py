"""The call nodes of a few-step model: which steps of a longer schedule its weights were distilled at."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Final, TypeGuard

from iris360.errors import IncompatibleWeightsError, InvalidRequestError

if TYPE_CHECKING:
    from collections.abc import Mapping


MIN_SCHEDULE_STEPS: Final = 2
"""The full schedule behind a few-step model has at least two steps."""


@dataclass(frozen=True, slots=True)
class Nodes:
    """The schedule indices a few-step model is called at, for one output width.

    Attributes:
        width: Output width these nodes belong to.
        text: Call indices of requests without photographs.
        images: Call indices of requests with photographs.
    """

    width: int
    text: tuple[int, ...]
    images: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FewStep:
    """The few-step declaration of a model's capability record.

    Attributes:
        calls: Number of transformer calls a request takes.
        schedule_steps: Number of steps of the schedule the calls are taken from.
        schedules: The nodes per output width, ascending by width.
    """

    calls: int
    schedule_steps: int
    schedules: tuple[Nodes, ...]

    @staticmethod
    def read(block: Mapping[str, object]) -> FewStep:
        """Read and validate the ``few_step`` block of a capability record.

        Args:
            block: The parsed block.

        Returns:
            The declaration.

        Raises:
            IncompatibleWeightsError: The block is malformed; a few-step model is never sampled at guessed nodes.
        """
        calls, steps, schedules = block.get("calls"), block.get("schedule_steps"), block.get("schedules")
        if not _count(calls) or not _count(steps) or steps < MIN_SCHEDULE_STEPS:
            msg = "its calls are not positive counts"
            raise _wrong(msg)
        if not isinstance(schedules, list) or not schedules:
            msg = "it declares no output width"
            raise _wrong(msg)
        nodes = tuple(_nodes(item, calls, steps) for item in schedules)
        widths = [item.width for item in nodes]
        if widths != sorted(set(widths)):
            msg = f"its widths {widths} are not ascending, each once"
            raise _wrong(msg)
        return FewStep(calls, steps, nodes)

    @property
    def widths(self) -> tuple[int, ...]:
        """The output widths the weights declare nodes for."""
        return tuple(schedule.width for schedule in self.schedules)

    def nodes(self, width: int, *, references: bool) -> tuple[int, ...]:
        """Return the call nodes of a request.

        Args:
            width: Output width of the request.
            references: Whether the request gives photographs.

        Returns:
            The schedule indices to call the transformer at.

        Raises:
            InvalidRequestError: The weights declare no nodes at this width.
        """
        for schedule in self.schedules:
            if schedule.width == width:
                return schedule.images if references else schedule.text
        declared = ", ".join(str(value) for value in self.widths)
        msg = f"these weights are {self.describe()} at the output widths {declared} only, not at {width}"
        raise InvalidRequestError(msg)

    def describe(self) -> str:
        """Describe the declaration in words, for error messages."""
        return f"distilled to {self.calls} calls at fixed nodes of a schedule of {self.schedule_steps} steps"


def _nodes(item: object, calls: int, steps: int) -> Nodes:
    if not isinstance(item, dict) or not _count(width := item.get("width")):
        msg = "a width is not a positive count"
        raise _wrong(msg)
    found: list[tuple[int, ...]] = []
    for key in ("text_nodes", "image_nodes"):
        listed = item.get(key)
        if not isinstance(listed, list) or not all(_index(node) for node in listed):
            msg = f"the {key} at {width} are not call indices"
            raise _wrong(msg)
        kept = tuple(int(node) for node in listed)
        ascending = all(first < second for first, second in pairwise(kept))
        if len(kept) != calls or kept[0] != 0 or kept[-1] >= steps or not ascending:
            msg = (
                f"the {key} {list(kept)} at {width} are not {calls} calls of a schedule of {steps} "
                "starting at call 0, strictly ascending"
            )
            raise _wrong(msg)
        found.append(kept)
    return Nodes(width, found[0], found[1])


def _count(value: object) -> TypeGuard[int]:
    return type(value) is int and value > 0


def _index(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def _wrong(reason: str) -> IncompatibleWeightsError:
    return IncompatibleWeightsError(
        f"the few-step declaration of these weights is wrong ({reason}): a few-step model "
        "is sampled only at the calls its weights declare"
    )
