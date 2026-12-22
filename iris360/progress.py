"""What the package is doing, as log lines of the ``iris360`` logger: one per phase, a few per denoising run.

The package emits; applications choose what to show. `show` prints the lines on stderr, as the command line, the
examples and the demo do. A model loaded while stderr is a terminal and nothing else chose (no handler on the
``iris360`` logger or the root logger, no ``IRIS360_QUIET``) shows them too (`show_on_terminal`), so a script run by
hand is never silent for minutes; ``IRIS360_QUIET=1`` or ``show(quiet=True)`` keeps it to warnings and errors.

Example:
    >>> import iris360.progress
    >>> iris360.progress.show(quiet=True)  # warnings and errors only
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

from iris360.names import IDENTIFIER

if TYPE_CHECKING:
    from collections.abc import Iterator

LOG: Final = logging.getLogger(IDENTIFIER)

FORMAT: Final = "%(asctime)s %(name)s %(levelname)s %(message)s"
"""How a shown line reads: ``12:01:07 iris360 INFO placement: ...``."""

UPDATES: Final = 5
"""Progress lines per denoising run, whatever its number of steps."""

QUIET: Final = f"{IDENTIFIER.upper()}_QUIET"
"""The environment variable that keeps a terminal to warnings and errors."""


@contextmanager
def phase(message: str) -> Iterator[None]:
    """Log one line when a phase ends: the message and the seconds it took.

    Args:
        message: What the phase did, such as ``"text encoder: 10.9 GiB on cpu"``.

    Yields:
        Nothing; the phase runs inside the block. A phase that raises logs nothing.
    """
    started = time.perf_counter()
    yield
    LOG.info("%s (%.1f s)", message, time.perf_counter() - started)


class Steps:
    """Log the progress of a denoising run `UPDATES` times, at evenly spaced steps and at the last one.

    Args:
        total: Steps of the run.

    Example:
        >>> steps = Steps(8)
        >>> for _ in range(8):
        ...     steps.advance()  # logs after steps 2, 4, 6 and 8
    """

    def __init__(self, total: int) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.total = total
        self.every = max(1, math.ceil(total / UPDATES))
        self.done = 0
        self.started = time.perf_counter()

    def advance(self) -> None:
        """Count one finished step, and log it when it is one of the reported ones."""
        self.done += 1
        if self.done % self.every and self.done != self.total:
            return
        elapsed = time.perf_counter() - self.started
        LOG.info("step %d/%d (%.1f s, %.2f s a step)", self.done, self.total, elapsed, elapsed / self.done)


def show(*, quiet: bool = False) -> None:
    """Print the package's log lines on stderr; for applications, not for libraries that use the package.

    The lines go to their own handler on the ``iris360`` logger, so the root logger and other libraries are left as
    they are. Calling it again replaces the handler.

    Args:
        quiet: Print only warnings and errors.
    """
    for handler in [handler for handler in LOG.handlers if getattr(handler, IDENTIFIER, False)]:
        LOG.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(FORMAT, datefmt="%H:%M:%S"))
    setattr(handler, IDENTIFIER, True)
    LOG.addHandler(handler)
    LOG.setLevel(logging.WARNING if quiet else logging.INFO)
    LOG.propagate = False


def show_on_terminal() -> bool:
    """Show the lines on stderr when it is a terminal and nothing else chose what to show.

    Nothing chose when neither the ``iris360`` logger nor the root logger has a handler, the ``iris360`` logger has
    no level of its own, and ``IRIS360_QUIET`` is not set. Models call it when they load.

    Returns:
        Whether it began to show them.
    """
    chosen = bool(LOG.handlers or logging.getLogger().handlers) or LOG.level != logging.NOTSET
    if chosen or os.environ.get(QUIET) or not sys.stderr.isatty():
        return False
    show()
    return True
