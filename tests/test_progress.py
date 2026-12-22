"""The package reports each phase and a few steps of each run, and shows them only when an application asks."""

from __future__ import annotations

import io
import logging
import sys
from typing import override

import pytest

from iris360.names import IDENTIFIER
from iris360.progress import LOG, QUIET, Steps, phase, show, show_on_terminal


@pytest.mark.parametrize(
    ("total", "reported"),
    [
        (8, ["2/8", "4/8", "6/8", "8/8"]),
        (50, ["10/50", "20/50", "30/50", "40/50", "50/50"]),
        (3, ["1/3", "2/3", "3/3"]),
    ],
)
def test_a_run_reports_a_few_evenly_spaced_steps_and_the_last(
    total: int, reported: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A run reports a few evenly spaced steps and the last."""
    caplog.set_level(logging.INFO, logger=IDENTIFIER)
    steps = Steps(total)
    for _ in range(total):
        steps.advance()
    assert [record.getMessage().split()[1] for record in caplog.records] == reported


def test_a_phase_logs_one_line_when_it_ends_and_none_when_it_fails(caplog: pytest.LogCaptureFixture) -> None:
    """A phase logs one line when it ends, and none when it fails."""
    caplog.set_level(logging.INFO, logger=IDENTIFIER)
    with phase("decoded 3200 x 1600 (tiled)"):
        pass
    with pytest.raises(ValueError, match="stop"), phase("never logged"):
        raise ValueError("stop")  # noqa: EM101  the message is the test's
    assert [record.getMessage().rsplit(" (", 1)[0] for record in caplog.records] == ["decoded 3200 x 1600 (tiled)"]


def test_show_prints_each_phase_or_only_warnings_once(capsys: pytest.CaptureFixture[str]) -> None:
    """Show prints each phase, or only warnings, once, through one handler."""
    show()
    LOG.info("placement: everything on the card")
    show(quiet=True)
    LOG.info("not shown")
    LOG.warning("precision: bf16")
    printed = capsys.readouterr().err.splitlines()
    assert [line.split(" ", 1)[1] for line in printed] == [
        f"{IDENTIFIER} INFO placement: everything on the card",
        f"{IDENTIFIER} WARNING precision: bf16",
    ]


class Terminal(io.StringIO):
    """A stderr that says it is a terminal."""

    @override
    def isatty(self) -> bool:
        """Say it is a terminal."""
        return True


def test_a_terminal_shows_progress_unless_something_else_chose(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a terminal the lines are shown, once; not when a handler, a level or IRIS360_QUIET chose otherwise."""
    monkeypatch.setattr(LOG, "handlers", [])
    monkeypatch.setattr(LOG, "level", logging.NOTSET)
    monkeypatch.setattr(LOG, "propagate", True)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    assert not show_on_terminal()
    terminal = Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setenv(QUIET, "1")
    assert not show_on_terminal()
    monkeypatch.delenv(QUIET)
    assert show_on_terminal()
    LOG.info("placement: everything on the card")
    assert "placement: everything on the card" in terminal.getvalue()
    assert not show_on_terminal()
