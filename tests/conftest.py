"""Fixtures: a tiny model repository in the published layout, its three models, and tiny recipes."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import huggingface_hub
import pytest

from iris360.model import DevBase, DevDistilled, DevFast
from iris360.names import IDENTIFIER
from iris360.text.writer import LocalWriter
from tests.tiny import TINY_BASE, TINY_DISTILLED, TINY_FAST, build_repository

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# Many-core hosts spend more time scheduling threads than computing the tiny models.
os.environ.setdefault("OMP_NUM_THREADS", "8")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test downloads anything."""

    def refuse(*args: object, **kwargs: object) -> str:
        msg = f"a test tried to download {args} {kwargs}"
        raise AssertionError(msg)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)


@pytest.fixture(autouse=True)
def package_log() -> Iterator[None]:
    """Leave the package's logger as each test found it: the command line and the examples configure it."""
    log = logging.getLogger(IDENTIFIER)
    handlers, level, propagate = list(log.handlers), log.level, log.propagate
    yield
    log.handlers[:] = handlers
    log.setLevel(level)
    log.propagate = propagate


@pytest.fixture(autouse=True)
def quiet_writer(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the enhancer's writer answer nothing, so every prompt is sent as typed and no test waits for it.

    The tiny language model writes noise for up to 640 tokens; the enhancer would reject it and keep the prompt
    anyway. Tests of the writer itself are marked ``real_writer``.
    """
    if request.node.get_closest_marker("real_writer") is None:
        monkeypatch.setattr(LocalWriter, "write", lambda _self, _system, _request, *, seed: "")  # noqa: ARG005  stub


@pytest.fixture
def tiny_recipes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the model classes sample the tiny weights at their toy width, as the pipeline loads them by class."""
    for cls, recipe in ((DevBase, TINY_BASE), (DevDistilled, TINY_DISTILLED), (DevFast, TINY_FAST)):
        monkeypatch.setattr(cls, "RECIPE", recipe)


@pytest.fixture(scope="session")
def repository(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny copy of the model repository: the shared parts at its root and one folder per published variant."""
    return build_repository(tmp_path_factory.mktemp("repository"))


@pytest.fixture(scope="session")
def base(repository: Path) -> DevBase:
    """The guided model of the tiny repository."""
    return DevBase(repository, device="cpu", recipe=TINY_BASE)


@pytest.fixture(scope="session")
def distilled(repository: Path) -> DevDistilled:
    """The guidance-distilled model of the tiny repository."""
    return DevDistilled(repository, device="cpu", recipe=TINY_DISTILLED, precision="bf16")


@pytest.fixture(scope="session")
def fast(repository: Path) -> DevFast:
    """The few-step model of the tiny repository."""
    return DevFast(repository, device="cpu", recipe=TINY_FAST, precision="bf16")


@pytest.fixture(scope="session")
def int8_repository(repository: Path) -> Path:
    """The tiny repository, which holds the 8-bit copies beside the full-precision weights, as published."""
    return repository


@pytest.fixture(scope="session")
def full_repository(repository: Path) -> Path:
    """The tiny repository's full-precision weights alone, without the 8-bit copies."""
    return repository.parent / f"{repository.name}-full"


@pytest.fixture(scope="session")
def fast8(int8_repository: Path) -> DevFast:
    """The few-step model of the tiny repository, from its 8-bit weights."""
    return DevFast(int8_repository, device="cpu", recipe=TINY_FAST, precision="int8")
