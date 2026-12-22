"""Which weights a model reads: the precision a caller asks for, resolved for its variant.

- ``"auto"`` (the default): the 8-bit weights, an inference optimisation, where they are published (``dev`` and
  ``fast``) and full precision for ``base``.
- ``"int8"``: the 8-bit weights (`iris360.int8`): one byte a value and one scale per output row, computed in
  bfloat16, on any card. ``compile()`` refuses them.
- ``"bf16"``: the full-precision weights, computed in bfloat16.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from iris360.errors import InvalidRequestError

if TYPE_CHECKING:
    from iris360.weights import Stored

type Precision = Literal["auto", "int8", "bf16"]
"""What a caller asks for; see the module's description."""

PRECISIONS: Final[tuple[Precision, ...]] = ("auto", "int8", "bf16")

INT8: Final = "8-bit weights, one scale per output row, computed in bf16"

COMPILED: Final[tuple[Precision, ...]] = ("bf16",)
"""The precisions ``compile()`` takes. Compiling the 8-bit weights does not finish: the first compiled step ran past
13 minutes on a B300 and past 31 minutes on an RTX 5080 at full use of the card, where it takes seconds otherwise."""


@dataclass(frozen=True, slots=True)
class Choice:
    """The weights a model reads, and why (``model.precision``).

    Attributes:
        stored: The weights read: ``"bf16"`` (full precision) or ``"int8"``.
        reason: Why, in words, for the log and ``model.precision.reason``.
        level: Logging level of the reason.
    """

    stored: Stored
    reason: str
    level: int = logging.INFO


UNDECIDED: Final = Choice("bf16", "bf16: not decided yet")
"""A model's precision record before its weights are read."""


def stored(precision: Precision, *, int8: bool) -> Stored:
    """Return the weights a precision reads.

    Args:
        precision: ``"auto"``, ``"int8"`` or ``"bf16"``.
        int8: Whether the model's 8-bit weights are published.

    Returns:
        ``"int8"`` for ``"int8"``, and for ``"auto"`` where the 8-bit weights are published; ``"bf16"`` otherwise.

    Example:
        >>> stored("auto", int8=True), stored("auto", int8=False), stored("bf16", int8=True)
        ('int8', 'bf16', 'bf16')
    """
    return "int8" if precision == "int8" or (precision == "auto" and int8) else "bf16"


def choose(precision: Precision, *, int8: bool) -> Choice:
    """Resolve a requested precision for a model, before its weights are read.

    Args:
        precision: ``"auto"``, ``"int8"`` or ``"bf16"``.
        int8: Whether the model's 8-bit weights are published.

    Returns:
        The choice.

    Raises:
        InvalidRequestError: The precision is unknown.

    Example:
        >>> choose("auto", int8=False).reason
        "bf16 (precision='auto'; this variant has no 8-bit weights)"
    """
    if precision not in PRECISIONS:
        msg = f"precision is one of {', '.join(PRECISIONS)}, not {precision!r}"
        raise InvalidRequestError(msg)
    if precision == "auto":
        if int8:
            return Choice("int8", f"{INT8} (precision='auto')")
        return Choice("bf16", "bf16 (precision='auto'; this variant has no 8-bit weights)")
    if precision == "int8":
        return Choice("int8", INT8)
    return Choice("bf16", "bf16 (precision='bf16')")


def refuse_compile(weights: Stored) -> None:
    """Refuse ``compile()`` on the 8-bit weights, before any work.

    Args:
        weights: The precision of the loaded weights.

    Raises:
        InvalidRequestError: The weights are the 8-bit ones; the message names the precision that compiles.
    """
    if weights == "int8":
        msg = (
            "compile() does not finish on the 8-bit weights (its first step ran past 13 minutes on a B300): load "
            "precision='bf16' to compile"
        )
        raise InvalidRequestError(msg)
