"""iris-360: seamless 360-degree equirectangular panoramas from text and up to four photographs.

The public API is importable from this module. Heavy dependencies (PyTorch, diffusers, transformers) load on first
use, so ``import iris360`` and ``python -m iris360.sample --help`` stay fast.

Example:
    >>> from iris360 import Iris360Pipeline
    >>> pipeline = Iris360Pipeline.from_pretrained("speridlabs/iris-360", variant="dev")  # doctest: +SKIP
    >>> pipeline("a quiet alpine lake at dawn", seed=7).save("lake.png")  # doctest: +SKIP
"""

from __future__ import annotations

import os
from importlib import import_module
from typing import TYPE_CHECKING

from iris360.names import DISPLAY_NAME, IDENTIFIER
from iris360.version import __version__

# Large and changing tensor shapes fragment CUDA memory; expandable segments let the allocator reuse it.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if TYPE_CHECKING:
    from iris360.errors import (
        IncompatibleWeightsError,
        InvalidReferenceError,
        InvalidRequestError,
        PanoramaError,
        PanoramaWarning,
    )
    from iris360.model import MODELS, DevBase, DevDistilled, DevFast, PanoramaModel
    from iris360.names import VARIANTS
    from iris360.panorama import Panorama
    from iris360.pipeline import Iris360Pipeline
    from iris360.presets import APPLE_SILICON, FASTEST, LOWEST_MEMORY, PRESETS, QUALITY, Preset, load
    from iris360.recipe import DEV_BASE_RECIPE, DEV_DISTILLED_RECIPE, DEV_FAST_RECIPE, NEGATIVE_PROMPT, Recipe
    from iris360.text.enhancer import EnhancedPrompt, Enhancer, EnhancerConfig

_LAZY: dict[str, str] = {
    "Iris360Pipeline": "iris360.pipeline",
    "VARIANTS": "iris360.names",
    "DevBase": "iris360.model",
    "DevDistilled": "iris360.model",
    "DevFast": "iris360.model",
    "PanoramaModel": "iris360.model",
    "MODELS": "iris360.model",
    "Panorama": "iris360.panorama",
    "Preset": "iris360.presets",
    "PRESETS": "iris360.presets",
    "QUALITY": "iris360.presets",
    "FASTEST": "iris360.presets",
    "LOWEST_MEMORY": "iris360.presets",
    "APPLE_SILICON": "iris360.presets",
    "load": "iris360.presets",
    "Recipe": "iris360.recipe",
    "DEV_BASE_RECIPE": "iris360.recipe",
    "DEV_DISTILLED_RECIPE": "iris360.recipe",
    "DEV_FAST_RECIPE": "iris360.recipe",
    "NEGATIVE_PROMPT": "iris360.recipe",
    "Enhancer": "iris360.text.enhancer",
    "EnhancerConfig": "iris360.text.enhancer",
    "EnhancedPrompt": "iris360.text.enhancer",
    "PanoramaError": "iris360.errors",
    "InvalidRequestError": "iris360.errors",
    "InvalidReferenceError": "iris360.errors",
    "IncompatibleWeightsError": "iris360.errors",
    "PanoramaWarning": "iris360.errors",
}


def __getattr__(name: str) -> object:
    """Import a public name on first use."""
    if name not in _LAZY:
        msg = f"module {IDENTIFIER!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value: object = getattr(import_module(_LAZY[name]), name)
    globals()[name] = value
    return value


__all__ = [
    "APPLE_SILICON",
    "DEV_BASE_RECIPE",
    "DEV_DISTILLED_RECIPE",
    "DEV_FAST_RECIPE",
    "DISPLAY_NAME",
    "FASTEST",
    "LOWEST_MEMORY",
    "MODELS",
    "NEGATIVE_PROMPT",
    "PRESETS",
    "QUALITY",
    "VARIANTS",
    "DevBase",
    "DevDistilled",
    "DevFast",
    "EnhancedPrompt",
    "Enhancer",
    "EnhancerConfig",
    "IncompatibleWeightsError",
    "InvalidReferenceError",
    "InvalidRequestError",
    "Iris360Pipeline",
    "Panorama",
    "PanoramaError",
    "PanoramaModel",
    "PanoramaWarning",
    "Preset",
    "Recipe",
    "__version__",
    "load",
]
