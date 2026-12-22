"""The README stays in step with the code.

Its imports are public, its flag table is the command's, its names are real, and every picture it shows is in the
repository.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import iris360
from iris360.names import PUBLISHED
from iris360.sample import build_parser

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def python_blocks() -> list[str]:
    """Return the code of the README's Python blocks."""
    return re.findall(r"^```python\n(.*?)^```", README, flags=re.MULTILINE | re.DOTALL)


def test_the_readme_imports_only_the_public_api() -> None:
    """The README imports only the public API."""
    blocks = python_blocks()
    assert blocks
    for block in blocks:
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(iris360.__name__):
                assert node.module == iris360.__name__
                assert {alias.name for alias in node.names} <= set(iris360.__all__)


FIRST_FLAGS = (
    "--prompt",
    "--no-enhance",
    "--image",
    "--variant",
    "--precision",
    "--seed",
    "--out",
    "--quality",
    "--weights",
    "--device",
    "--quiet",
)
"""The flags a first user needs: the README's table lists these, the rest are in ``--help``."""


def test_the_flag_table_lists_the_first_flags_in_the_order_of_help() -> None:
    """The flag table lists the flags a first user needs, real ones, in the order ``--help`` gives them."""
    listed = re.findall(r"^\| `(--[a-z-]+)` \|", README, flags=re.MULTILINE)
    flags = [option for action in build_parser()._actions for option in action.option_strings]
    assert listed == [flag for flag in flags if flag in FIRST_FLAGS]
    assert listed == list(FIRST_FLAGS)


def test_the_readme_names_the_published_variants() -> None:
    """The README names the published variants, their folders, and how to leave the default 8-bit weights."""
    for item in PUBLISHED:
        assert f"`{item.folder}/`" in README
        assert f'variant="{item.name}"' in README.replace("'", '"')
    assert 'precision="bf16"' in README
    assert all(f"`{item.folder}-int8/`" in README for item in PUBLISHED if item.int8)


def test_every_picture_and_video_the_readme_shows_is_in_the_repository() -> None:
    """Every picture and video the README shows is in the repository."""
    media = re.findall(r'<(?:img|video|source)\b[^>]*?\bsrc="([^"]+)"|!\[[^\]]*\]\(([^)\s]+)', README)
    local = [first or second for first, second in media if not re.match(r"[a-z]+:", first or second)]
    assert local
    assert [path for path in local if not (ROOT / path).is_file()] == []


def test_the_readme_holds_no_note_for_its_authors() -> None:
    """The README holds no note for its authors."""
    assert "<!--" not in README
    assert not re.search(r"RELEASE[:]|PLAN\.md|staging/", README)


def test_the_only_optional_extra_is_the_demo() -> None:
    """Two ways to load the weights need no extra: the only optional one is the demo's, as the README installs it."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert list(project["optional-dependencies"]) == ["demo"]
    assert set(re.findall(r"--extra (\w+)", README)) <= {"demo"}
    assert "iris360[" not in README
