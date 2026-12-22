"""The three models of the Dev family."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from iris360.model.base import PanoramaModel
from iris360.names import DEV_BASE, DEV_DISTILLED, DEV_FAST
from iris360.recipe import DEV_BASE_RECIPE, DEV_DISTILLED_RECIPE, DEV_FAST_RECIPE

if TYPE_CHECKING:
    from iris360.names import ModelName
    from iris360.recipe import Recipe


class DevBase(PanoramaModel):
    """Dev base: the guided model, for research, fine-tuning and requests that need their own guidance.

    Text requests take text guidance 3.5 against the negative prompt (two forwards a step); requests with photographs
    take joint guidance while sigma >= 0.95 and the negative term below it (113 forwards in 50 steps). Samples
    3200 x 1600 only, like the other two. Takes ``cfg`` and ``negative``.
    """

    NAME: ClassVar[ModelName] = DEV_BASE
    RECIPE: ClassVar[Recipe] = DEV_BASE_RECIPE


class DevDistilled(PanoramaModel):
    """Dev distilled: Dev base's guidance distilled into the weights; the default model.

    One conditional forward a step, 50 steps, 3200 x 1600: about half the time of Dev base for the same request.
    Takes no ``cfg`` and no ``negative`` (both are in the weights); use `DevBase` for them.
    """

    NAME: ClassVar[ModelName] = DEV_DISTILLED
    RECIPE: ClassVar[Recipe] = DEV_DISTILLED_RECIPE


class DevFast(PanoramaModel):
    """Dev fast: Dev distilled in 8 calls at fixed nodes of its 50-step schedule, 3200 x 1600.

    The fastest model. Takes no ``cfg``, no ``negative`` and no other number of steps; use `DevDistilled` for any
    number of steps.
    """

    NAME: ClassVar[ModelName] = DEV_FAST
    RECIPE: ClassVar[Recipe] = DEV_FAST_RECIPE
