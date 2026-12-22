"""Presets: named, documented ways to load a model for a goal or a kind of hardware.

A preset is a frozen dataclass. Use one as it is (``load("fastest")``), or derive your own with
``dataclasses.replace(FASTEST, model="dev-distilled")``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from iris360.model import MODELS
from iris360.names import DEV_DISTILLED, DEV_FAST, MODEL_NAMES, published
from iris360.precision import COMPILED, stored
from iris360.text.enhancer import DEFAULT_ENHANCER

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.model import PanoramaModel
    from iris360.names import ModelName
    from iris360.precision import Precision
    from iris360.text.enhancer import EnhancerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Preset:
    """How to load a model.

    Attributes:
        name: The preset's name.
        model: Which model to load.
        summary: What the preset is for, in one sentence.
        device: ``"auto"`` (fastest placement that fits the CUDA card), ``"cuda"``, ``"cuda:N"``, ``"mps"`` or
            ``"cpu"``. With `offload`, the card components are copied to.
        text_encoder_device: Where the text encoder lives, when not with the other components.
        offload: Keep every component in host memory and copy one at a time to `device` while it runs.
        pin_memory: Pin the offloaded host copies (faster; the process then needs about 41 GiB of host memory);
            None pins when the machine allows it.
        tiled_decode: Decode the panorama in tiles (4.0 GiB instead of 27.4 GiB at 3200 x 1600).
        compile: Compile the transformer's repeated blocks (10-30 s on the first request of each shape); it takes
            the full-precision weights only (``precision="bf16"``).
        precision: ``"auto"`` (the 8-bit weights where published), ``"int8"`` or ``"bf16"``.
        enhancer: The prompt enhancer's settings, or None to load the text encoder alone and never rewrite.
    """

    name: str
    model: ModelName
    summary: str
    device: str = "auto"
    text_encoder_device: str | None = None
    offload: bool = False
    pin_memory: bool | None = None
    tiled_decode: bool = False
    compile: bool = False
    precision: Precision = "auto"
    enhancer: EnhancerConfig | None = DEFAULT_ENHANCER

    def __post_init__(self) -> None:
        """Refuse presets that cannot load.

        Raises:
            ValueError: The model is unknown, compilation is asked for on the 8-bit weights, or offload is combined
                with a device that is not a CUDA card or a separate text encoder device.
        """
        if self.model not in MODEL_NAMES:
            msg = f"unknown model {self.model!r}; the models are {', '.join(MODEL_NAMES)}"
            raise ValueError(msg)
        variant = published(self.model)
        if self.compile and stored(self.precision, int8=variant is not None and variant.int8) == "int8":
            msg = f"compile needs the full-precision weights: give precision {' or '.join(map(repr, COMPILED))}"
            raise ValueError(msg)
        if not self.offload:
            return
        if not self.device.startswith("cuda"):
            msg = "offload copies components to a CUDA card: give device='cuda' or 'cuda:N'"
            raise ValueError(msg)
        if self.text_encoder_device is not None:
            msg = "offload moves every component itself: leave text_encoder_device unset"
            raise ValueError(msg)

    def load(self, weights: str | Path | None = None, *, revision: str | None = None) -> PanoramaModel:
        """Load the preset's model and apply the preset.

        Args:
            weights: The model repository's id or a local copy of it; None loads the release repository.
            revision: Commit, branch or tag of the model repository.

        Returns:
            The configured model.
        """
        cls = MODELS[self.model]
        if self.offload:
            model = cls(weights, revision=revision, device="cpu", precision=self.precision, enhancer=self.enhancer)
            model.enable_model_cpu_offload(self.device, pin_memory=self.pin_memory)
        else:
            model = cls(
                weights,
                revision=revision,
                device=self.device,
                text_encoder_device=self.text_encoder_device,
                precision=self.precision,
                enhancer=self.enhancer,
            )
        if self.tiled_decode:
            model.enable_vae_tiling()
        if self.compile:
            model.compile()
        return model


QUALITY: Final = Preset(
    name="quality",
    model=DEV_DISTILLED,
    summary="Dev distilled at its 50 steps, placed as fast as the card allows; the default.",
)
FASTEST: Final = Preset(
    name="fastest",
    model=DEV_FAST,
    compile=True,
    precision="bf16",
    summary="Dev fast in 8 steps, full-precision weights, compiled.",
)
LOWEST_MEMORY: Final = Preset(
    name="lowest-memory",
    model=DEV_FAST,
    device="cuda",
    offload=True,
    tiled_decode=True,
    summary="The 8-bit weights in host memory, one component on the card at a time, tiled decode.",
)
APPLE_SILICON: Final = Preset(
    name="apple-silicon",
    model=DEV_FAST,
    device="mps",
    tiled_decode=True,
    summary="Dev fast on the Metal (MPS) backend of an Apple-silicon Mac, tiled decode; not measured yet.",
)

PRESETS: Final[dict[str, Preset]] = {preset.name: preset for preset in (QUALITY, FASTEST, LOWEST_MEMORY, APPLE_SILICON)}
"""Every preset by name."""


def load(
    preset: Preset | str = "quality", weights: str | Path | None = None, *, revision: str | None = None
) -> PanoramaModel:
    """Load a model with a preset.

    Args:
        preset: A `Preset` or the name of one in `PRESETS`.
        weights: The model repository's id or a local copy of it; None loads the release repository.
        revision: Commit, branch or tag of the model repository.

    Returns:
        The configured model.

    Raises:
        ValueError: The preset name is unknown.

    Example:
        >>> from iris360 import load
        >>> model = load("fastest")  # doctest: +SKIP
        >>> model("a sunlit greenhouse full of ferns", seed=3).save("greenhouse.png")  # doctest: +SKIP
    """
    if isinstance(preset, str):
        if preset not in PRESETS:
            msg = f"unknown preset {preset!r}; the presets are {', '.join(PRESETS)}"
            raise ValueError(msg)
        preset = PRESETS[preset]
    return preset.load(weights, revision=revision)
