"""Sampling recipes: the guidance, flow shifts, sizes and texts each model expects.

A recipe is data. The model classes read it and never hard-code a scale, so a variant is a `dataclasses.replace`
of a published recipe, and the checks in `Recipe.__post_init__` refuse combinations that would sample the weights in
a way they were never trained for.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final

from iris360.errors import InvalidRequestError
from iris360.names import DEV_BASE, DEV_DISTILLED, called

if TYPE_CHECKING:
    from iris360.names import ModelName

STEPS: Final = 50
"""Default number of denoising steps of the 50-step models."""

MAX_STEPS: Final = 200
"""Largest number of steps a request may ask for."""

POLE_DEFECTS: Final = (
    "Visible equipment obstructs part of the panorama.",
    "An opaque cover or missing region is visible in the panorama.",
    "Localized blur or smearing is visible in the panorama.",
)
"""Three sentences of the default negative prompt, one per kind of capture defect at the poles."""

CAMERA_TRIPOD: Final = "Camera tripod."
"""The sentence of the default negative prompt that names the camera's stand."""

NEGATIVE_PROMPT: Final = " ".join((*POLE_DEFECTS, CAMERA_TRIPOD))
"""The default negative prompt of the guided model, word for word: it steers away from capture defects."""

NO_PEOPLE: Final = "No people are present anywhere in the space."
"""The sentence placed in every caption unless a request asks for people."""

TEMPLATE: Final = (
    "A seamless 360-degree equirectangular panorama of {prompt}, with continuous left-right wrap, a stable horizon, "
    "natural lighting, and detailed textures."
)
"""The text every caption is wrapped in, the one the models expect."""

REFERENCE_ONLY: Final = (
    "A seamless 360-degree equirectangular panorama, with continuous left-right wrap, a stable horizon, natural "
    "lighting, and detailed textures."
)
"""The whole text of a request that gives photographs and no caption."""

SHAPE_MULTIPLE: Final = 16
"""Photograph shapes are multiples of 16 pixels: one token of the autoencoder's latents a side."""

TEXT_SHIFT: Final = 3.0
"""Flow shift (mu) of text requests at 3200 x 1600."""

REFERENCE_SHIFT: Final = 1.86499306
"""Flow shift (mu) of requests with photographs at 3200 x 1600."""

VIEW_SHAPES: Final[tuple[tuple[int, int], ...]] = (
    (1024, 1024), (1440, 720), (720, 1440), (1152, 864), (864, 1152), (1248, 832), (832, 1248), (1280, 720),
    (720, 1280), (1728, 576), (576, 1728),
)  # fmt: skip
"""The eleven photograph shapes (width, height) of about one megapixel the models take."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """How a model samples a request.

    Attributes:
        cfg: Text guidance scale of requests without photographs; 1 means one conditional forward a step.
        joint_cfg: Joint guidance scale of requests with photographs, or None for text guidance only.
        joint_cfg_views: Joint scale per number of photographs, overriding `joint_cfg`.
        joint_cfg_caption: Joint scale of requests that give photographs and a caption.
        joint_sigma_floor: Joint guidance runs while sigma is at or above this value; below it the negative term
            alone guides. None runs joint guidance at every step.
        negative_cfg: Scale of the negative term of joint guidance.
        negative: Default negative prompt; empty for a guidance-distilled recipe.
        no_people: Sentence placed in the caption unless a request asks for people.
        mu: Flow shift of text requests per output width; widths not listed use diffusers' empirical shift.
        view_mu: Flow shift of requests with photographs per output width.
        steps: Default number of steps.
        width: Default output width (the height is half of it).
        widths: Output widths the weights make; other widths are refused.
        max_references: Largest number of photographs in a request.
        view_shapes: Supported photograph shapes; every photograph is conformed to the nearest one.
        guidance_distilled: The guidance is in the weights: one conditional forward a step, no scale, no negative.
        guided_model: The model that takes a scale and a negative prompt instead (distilled recipes only).
        full_steps: Steps of the full schedule a few-step recipe calls at fixed nodes of.
        full_model: The model that samples every step of that schedule and takes any number of steps instead
            (few-step recipes only).
    """

    cfg: float
    joint_cfg: float | None = None
    joint_cfg_views: dict[int, float] = field(default_factory=dict)
    joint_cfg_caption: float | None = None
    joint_sigma_floor: float | None = None
    negative_cfg: float | None = None
    negative: str = ""
    no_people: str = NO_PEOPLE
    mu: dict[int, float] = field(default_factory=dict)
    view_mu: dict[int, float] = field(default_factory=dict)
    steps: int = STEPS
    width: int
    widths: tuple[int, ...]
    max_references: int
    view_shapes: tuple[tuple[int, int], ...] = VIEW_SHAPES
    guidance_distilled: bool = False
    guided_model: ModelName | None = None
    full_steps: int | None = None
    full_model: ModelName | None = None

    def __post_init__(self) -> None:
        """Refuse recipes that would sample weights in a way they were not trained for.

        Raises:
            ValueError: The recipe is inconsistent; the message names the rule.
        """
        self._check_scales()
        self._check_geometry()
        self._check_distillation()
        self._check_few_step()

    def _check_scales(self) -> None:
        named = (self.joint_cfg, self.joint_cfg_caption, self.negative_cfg)
        scales = (self.cfg, *(scale for scale in named if scale is not None), *self.joint_cfg_views.values())
        if min(scales) < 1:
            msg = f"guidance scales start at 1, got {scales}"
            raise ValueError(msg)
        joint_only = bool(self.joint_cfg_views) or self.joint_cfg_caption is not None
        if self.joint_cfg is None and (joint_only or self.joint_sigma_floor is not None):
            msg = "scales per photograph count, caption scales and sigma floors belong to joint guidance"
            raise ValueError(msg)
        if (self.joint_cfg is None) != (self.negative_cfg is None):
            msg = "a negative-term scale belongs to joint guidance: give both or neither"
            raise ValueError(msg)
        if self.joint_sigma_floor is None:
            return
        if not 0 <= self.joint_sigma_floor < 1:
            msg = f"the sigma floor of joint guidance is in [0, 1), got {self.joint_sigma_floor}"
            raise ValueError(msg)
        if self.negative_cfg is not None and self.cfg != 1 + self.negative_cfg:
            msg = "below the sigma floor the negative term guides alone: cfg must be 1 + negative_cfg"
            raise ValueError(msg)

    def _check_geometry(self) -> None:
        if not self.widths or self.width not in self.widths:
            msg = f"the default width {self.width} is not one of the supported widths {self.widths}"
            raise ValueError(msg)
        if self.steps < 1 or self.max_references < 1:
            msg = "steps and photographs start at 1"
            raise ValueError(msg)
        if not self.view_shapes or any(
            min(shape) < SHAPE_MULTIPLE or shape[0] % SHAPE_MULTIPLE or shape[1] % SHAPE_MULTIPLE
            for shape in self.view_shapes
        ):
            msg = f"supported photograph shapes are positive multiples of 16, got {self.view_shapes}"
            raise ValueError(msg)

    def _check_distillation(self) -> None:
        guided = self.cfg != 1 or self.joint_cfg is not None or bool(self.negative)
        if self.guidance_distilled and guided:
            msg = (
                "a guidance-distilled recipe samples one conditional forward a step: cfg 1, no joint "
                "guidance and no negative prompt"
            )
            raise ValueError(msg)
        if self.guided_model is not None and not self.guidance_distilled:
            msg = "a guided model is named by a guidance-distilled recipe only"
            raise ValueError(msg)

    def _check_few_step(self) -> None:
        if self.full_steps is None:
            if self.full_model is not None:
                msg = "a full-schedule model is named by a few-step recipe only"
                raise ValueError(msg)
            return
        if not (self.guidance_distilled and self.full_model and self.steps < self.full_steps <= MAX_STEPS):
            msg = (
                f"a few-step recipe is guidance-distilled, names its full-schedule model and samples fewer "
                f"calls than its full schedule of at most {MAX_STEPS}"
            )
            raise ValueError(msg)

    @property
    def few_step(self) -> bool:
        """Whether the weights are distilled to a few calls at fixed nodes of a longer schedule."""
        return self.full_steps is not None

    @property
    def schedule_steps(self) -> int:
        """Number of steps of the schedule the calls are taken from: the full one for a few-step recipe."""
        return self.steps if self.full_steps is None else self.full_steps

    def joint_scale(self, photographs: int, *, caption: bool) -> float | None:
        """Return the joint guidance scale of a request with photographs.

        Args:
            photographs: Number of photographs in the request.
            caption: Whether the request also gives a caption.

        Returns:
            The scale, or None when the recipe has no joint guidance.
        """
        if self.joint_cfg is None:
            return None
        if caption and self.joint_cfg_caption is not None:
            return self.joint_cfg_caption
        return self.joint_cfg_views.get(photographs, self.joint_cfg)

    def flow_shift(self, width: int, *, references: bool) -> float | None:
        """Return the flow shift (mu) of a request.

        Args:
            width: Output width.
            references: Whether the request gives photographs.

        Returns:
            The trained shift, or None to use diffusers' empirical shift for the number of tokens.
        """
        if references and width in self.view_mu:
            return self.view_mu[width]
        return self.mu.get(width)

    def check_width(self, width: int) -> None:
        """Refuse an output width the weights do not make.

        Args:
            width: Requested output width.

        Raises:
            InvalidRequestError: The width is not one of `widths`.
        """
        if width not in self.widths:
            made = ", ".join(f"{value} x {value // 2}" for value in self.widths)
            msg = f"this model makes {made} only, not {width} x {width // 2}"
            raise InvalidRequestError(msg)

    def few_step_refusal(self) -> str:
        """Explain why a few-step model takes no other number of steps, and which model does."""
        instead = f"; {called(self.full_model)} takes any number of steps" if self.full_model else ""
        return (
            f"this model is distilled to {self.steps} calls at fixed nodes of a schedule of {self.full_steps} "
            f"steps: its weights are right only there, so it takes no other number of steps (leave steps unset)"
            f"{instead}"
        )

    def distilled_refusal(self) -> str:
        """Explain why a guidance-distilled model takes no scale or negative prompt, and which model does."""
        instead = f"; {called(self.guided_model)} takes both" if self.guided_model else ""
        return (
            "this model is guidance-distilled: its guidance and its negative prompt are in its weights, so it "
            f"takes no cfg and no negative prompt (leave both unset){instead}"
        )


DEV_BASE_RECIPE: Final = Recipe(
    cfg=3.5,
    joint_cfg=8.0,
    joint_cfg_views={1: 6.0, 2: 12.0},
    joint_cfg_caption=4.5,
    joint_sigma_floor=0.95,
    negative_cfg=2.5,
    negative=NEGATIVE_PROMPT,
    mu={3200: TEXT_SHIFT},
    view_mu={3200: REFERENCE_SHIFT},
    width=3200,
    widths=(3200,),
    max_references=4,
)
"""Dev base: text guidance 3.5 against the negative prompt; with photographs, joint guidance while sigma >= 0.95."""

DEV_DISTILLED_RECIPE: Final = Recipe(
    cfg=1.0,
    mu={3200: TEXT_SHIFT},
    view_mu={3200: REFERENCE_SHIFT},
    width=3200,
    widths=(3200,),
    max_references=4,
    guidance_distilled=True,
    guided_model=DEV_BASE,
)
"""Dev distilled: Dev base's guidance in the weights, one conditional forward a step, 50 steps, 3200 x 1600."""

DEV_FAST_RECIPE: Final = replace(
    DEV_DISTILLED_RECIPE,
    steps=8,
    full_steps=DEV_DISTILLED_RECIPE.steps,
    full_model=DEV_DISTILLED,
)
"""Dev fast: Dev distilled in 8 calls at fixed nodes of its 50-step schedule, 3200 x 1600."""
