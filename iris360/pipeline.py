"""The pipeline: one published variant, loaded by name, called with a caption, photographs, or both."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from iris360.model import MODELS
from iris360.names import DEFAULT_VARIANT, REPOSITORY, find_variant
from iris360.text.enhancer import DEFAULT_ENHANCER

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from iris360.model import PanoramaModel
    from iris360.model.base import Device
    from iris360.names import Variant
    from iris360.panorama import Panorama
    from iris360.precision import Precision
    from iris360.reference import ReferenceLike
    from iris360.text.enhancer import EnhancerConfig


class Iris360Pipeline:
    """A published variant of the model, ready to turn captions and photographs into panoramas.

    Load one with `from_pretrained`. The model behind it (`model`) is a ``torch.nn.Module`` with the memory and
    speed controls: ``compile()``, ``enable_vae_tiling()``, ``park_text_encoder()``, ``enable_model_cpu_offload()``.

    Args:
        model: The loaded model.
        variant: The published variant it samples.

    Example:
        >>> from iris360 import Iris360Pipeline
        >>> pipeline = Iris360Pipeline.from_pretrained("speridlabs/iris-360", variant="dev")  # doctest: +SKIP
        >>> pipeline("a quiet alpine lake at dawn", seed=7).save("lake.png")  # doctest: +SKIP
    """

    def __init__(self, model: PanoramaModel, variant: Variant) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.model = model
        self.variant = variant

    @classmethod
    def from_pretrained(  # noqa: PLR0913  keyword-only options of the public API
        cls,
        repository: str | Path = REPOSITORY,
        *,
        variant: str = DEFAULT_VARIANT,
        revision: str | None = None,
        device: Device = "auto",
        text_encoder_device: Device | None = None,
        precision: Precision = "auto",
        share: Iris360Pipeline | None = None,
        enhancer: EnhancerConfig | None = DEFAULT_ENHANCER,
    ) -> Self:
        """Load a published variant.

        The variant's folder of the repository and the parts every variant shares (text encoder, tokenizer,
        autoencoder, scheduler) are downloaded on first use; the other variants' folders are not.

        Args:
            repository: The model repository's id, or a local copy of it (``hf download speridlabs/iris-360
                --local-dir <folder>``).
            variant: ``"dev"`` (guidance-distilled, 50 steps; the default), ``"fast"`` (8 steps) or ``"base"``
                (the guided research model, which takes ``cfg`` and ``negative``).
            revision: Commit, branch or tag of the model repository; None uses the pinned revision.
            device: ``"auto"`` picks the fastest placement that fits the CUDA card; otherwise ``"cuda"``,
                ``"cuda:N"``, ``"mps"`` or ``"cpu"``.
            text_encoder_device: Where the text encoder lives, when not with the other components (``"cpu"``).
            precision: ``"auto"`` (the default): the 8-bit weights of ``dev`` and ``fast`` (half the weights'
                memory, the same pictures to the eye) on every card, full precision for ``base``. ``"int8"`` or
                ``"bf16"`` asks for one; ``compile()`` takes ``"bf16"``.
            share: A pipeline loaded from the same repository copy whose text encoder and autoencoder this one
                reuses instead of loading its own; both stay where they were loaded.
            enhancer: The prompt enhancer's settings (`EnhancerConfig`): the text encoder's language model is then
                loaded whole and rewrites prompts by direction before they are encoded. None never rewrites
                and loads less.

        Returns:
            The pipeline.

        Raises:
            InvalidRequestError: The variant is not published, ``device="auto"`` has no CUDA card that fits, or
                `share` cannot be shared.
            IncompatibleWeightsError: The weights are missing, of another model, or could not be downloaded; the
                message says what to do.
        """
        chosen = find_variant(variant)
        model = MODELS[chosen.model](
            repository,
            revision=revision,
            device=device,
            text_encoder_device=text_encoder_device,
            precision=precision,
            share=share.model if share is not None else None,
            enhancer=enhancer,
        )
        return cls(model, chosen)

    def __call__(  # noqa: PLR0913  keyword-only options of the public API
        self,
        prompt: str = "",
        *,
        images: ReferenceLike | Sequence[ReferenceLike] = (),
        seed: int = 0,
        width: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        negative: str | None = None,
        no_people: bool = True,
        enhance: bool | None = None,
    ) -> Panorama:
        """Generate one panorama from a caption, up to four photographs, or both.

        Args:
            prompt: The caption: the place, its things with their materials and colours, and its light. Empty when
                the photographs alone describe the place.
            images: Up to four photographs of one place (paths, PIL images, arrays or tensors); the first is placed
                straight ahead, unless the caption names directions ("Ahead, ...", "To the left, ..."): then the
                caption sets the heading and every photograph goes where its content fits.
            seed: Seed of the starting noise.
            width: Output width (the height is half of it); None uses the variant's. Every variant takes 3200 only.
            steps: Sampling steps; None uses the variant's. ``fast`` takes no other number.
            cfg: Guidance scale, ``base`` only: of the caption for a text request, the joint scale with photographs.
                None uses the variant's.
            negative: Negative prompt, ``base`` only; None uses the model's own, ``""`` none.
            no_people: Say in the caption that no people are present, as the template does.
            enhance: Rewrite the caption by direction first: None (the default) rewrites a caption alone and sends a
                caption with photographs as typed; True rewrites any caption; False never. Photographs alone are
                never rewritten.

        Returns:
            The panorama; ``save("out.png")`` writes it with the metadata 360-degree viewers read, and
            ``panorama.prompt`` holds the caption sent to the model and whether it was rewritten.

        Raises:
            InvalidRequestError: The request asks for something the variant was not trained for; the message says
                what it takes instead.
        """
        return self.model(
            prompt,
            references=images,
            seed=seed,
            width=width,
            steps=steps,
            cfg=cfg,
            negative=negative,
            no_people=no_people,
            enhance=enhance,
        )
