"""The names in `iris360.names` are the ones the package, the repositories and the variant folders use."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import iris360
from iris360 import names
from iris360.errors import InvalidRequestError
from iris360.model import MODELS

ROOT = Path(__file__).resolve().parents[1]


def test_the_package_and_the_project_carry_the_names() -> None:
    """The package and the project carry the names."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == names.DISPLAY_NAME
    assert project["version"] == iris360.__version__
    assert project["license-files"] == ["LICENSE.md", "LICENSE-FLUX.md"]
    assert "license" not in project
    assert "scripts" not in project
    assert (ROOT / names.IDENTIFIER / "__init__.py").exists()
    assert iris360.__name__ == names.IDENTIFIER


def test_every_published_variant_is_a_folder_of_the_one_repository() -> None:
    """Every published variant is a folder of the one repository."""
    assert names.REPOSITORY == f"{names.NAMESPACE}/{names.DISPLAY_NAME}" == "speridlabs/iris-360"
    assert names.GITHUB == "https://github.com/speridlabs/iris-360"
    assert [(item.name, item.folder, item.model) for item in names.PUBLISHED] == [
        ("dev", "Iris-360-dev", names.DEV_DISTILLED),
        ("fast", "Iris-360-fast", names.DEV_FAST),
        ("base", "Iris-360-dev-base", names.DEV_BASE),
    ]
    assert names.DEFAULT_VARIANT == "dev"
    assert names.find_variant("fast").model == names.DEV_FAST
    assert all(item.model in MODELS for item in names.PUBLISHED)
    assert names.published(names.DEV_BASE) == names.VARIANTS["base"]
    assert names.called(names.DEV_BASE) == "variant 'base' (dev-base)"


def test_an_unpublished_variant_is_refused_with_the_published_ones() -> None:
    """An unpublished variant is refused with the published ones."""
    with pytest.raises(InvalidRequestError, match="the published variants are dev, fast, base"):
        names.find_variant("nonexistent")


def test_every_public_name_is_importable() -> None:
    """Every public name is importable."""
    for name in iris360.__all__:
        assert getattr(iris360, name) is not None
