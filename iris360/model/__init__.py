"""The models of the family and the table that names them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from iris360.model.base import PanoramaModel
from iris360.model.dev import DevBase, DevDistilled, DevFast

if TYPE_CHECKING:
    from iris360.names import ModelName

MODELS: Final[dict[ModelName, type[PanoramaModel]]] = {cls.NAME: cls for cls in (DevBase, DevDistilled, DevFast)}
"""Model class per model name."""

__all__ = ["MODELS", "DevBase", "DevDistilled", "DevFast", "PanoramaModel"]
