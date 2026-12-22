"""Public names of the release: the one place the package writes them.

Every other module, the command line and the demo take the names from here, so the display name, the identifier,
the repositories and the variant folders can only disagree if this file is edited by hand somewhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from iris360.errors import InvalidRequestError

DISPLAY_NAME: Final = "iris-360"
"""The name of the model family as people read it; also the name of its repositories."""

IDENTIFIER: Final = "iris360"
"""The name wherever a hyphen is not allowed: the Python package, its logger and its environment variables."""

NAMESPACE: Final = "speridlabs"
"""The owner of the GitHub and Hugging Face repositories."""

REPOSITORY: Final = f"{NAMESPACE}/{DISPLAY_NAME}"
"""The Hugging Face model repository of the release (the Space has the same name)."""

GITHUB: Final = f"https://github.com/{NAMESPACE}/{DISPLAY_NAME}"
"""The source repository of this package."""

PROJECT_PAGE: Final = f"https://speridlabs.com/research/{DISPLAY_NAME}"
"""The project page of the release."""

FOLDER_PREFIX: Final = DISPLAY_NAME.capitalize()
"""Prefix of the variant folders of the model repository: ``Iris-360-dev``, ``Iris-360-fast``, ``Iris-360-dev-base``."""

type ModelName = Literal["dev-base", "dev-distilled", "dev-fast"]
"""The name of each model of the family; each has its own class and recipe."""

DEV_BASE: Final[ModelName] = "dev-base"
DEV_DISTILLED: Final[ModelName] = "dev-distilled"
DEV_FAST: Final[ModelName] = "dev-fast"
MODEL_NAMES: Final[tuple[ModelName, ...]] = (DEV_BASE, DEV_DISTILLED, DEV_FAST)


@dataclass(frozen=True, slots=True)
class Variant:
    """A published weight set: one folder of the model repository and the model that samples it.

    Attributes:
        name: The variant's name in the Python API and on the command line, for instance ``"dev"``.
        folder: The variant's folder in the model repository, for instance ``"Iris-360-dev"``.
        model: The model whose class and recipe sample these weights.
        summary: What the variant is, in a few words.
        int8: Whether the model repository also holds its 8-bit weights (`iris360.int8`).
    """

    name: str
    folder: str
    model: ModelName
    summary: str
    int8: bool = False


PUBLISHED: Final[tuple[Variant, ...]] = (
    Variant("dev", f"{FOLDER_PREFIX}-dev", DEV_DISTILLED, "guidance-distilled, 50 steps", int8=True),
    Variant("fast", f"{FOLDER_PREFIX}-fast", DEV_FAST, "8 steps", int8=True),
    Variant("base", f"{FOLDER_PREFIX}-dev-base", DEV_BASE, "guided research model: cfg and negative prompt"),
)
"""The variants in the model repository, the default first. Publishing another one is one more line here."""

VARIANTS: Final[dict[str, Variant]] = {item.name: item for item in PUBLISHED}
"""Every published variant by name."""

DEFAULT_VARIANT: Final = PUBLISHED[0].name
"""The variant loaded when none is named: ``dev``. The guided ``base`` is never a default."""


def find_variant(name: str) -> Variant:
    """Return a published variant by name.

    Args:
        name: A key of `VARIANTS`, for instance ``"fast"``.

    Returns:
        The variant.

    Raises:
        InvalidRequestError: No published variant has this name.
    """
    if name not in VARIANTS:
        msg = f"unknown variant {name!r}; the published variants are {', '.join(VARIANTS)}"
        raise InvalidRequestError(msg)
    return VARIANTS[name]


def published(model: ModelName) -> Variant | None:
    """Return the published variant a model samples, or None when its weights are not published.

    Args:
        model: The model's name.

    Returns:
        The variant, or None.
    """
    return next((item for item in PUBLISHED if item.model == model), None)


def called(model: ModelName) -> str:
    """Name a model as a user of the pipeline names it: by its variant when it is published.

    Args:
        model: The model's name.

    Returns:
        For instance ``"variant 'base' (dev-base)"``.
    """
    item = published(model)
    return f"variant {item.name!r} ({model})" if item is not None else model
