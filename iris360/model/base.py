"""The panorama model: loading, placement and the request path shared by every model of the family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self, cast, override

import torch
from PIL import Image

from iris360 import int8
from iris360.capabilities import Capabilities
from iris360.diffusion.conditioning import Conditioning, JointGuidance
from iris360.diffusion.denoiser import Denoiser
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.model.memory import DEV_MEMORY, GIB, RESIDENCES, Planner, Weights, card_for
from iris360.model.writing import Asked, PromptWriting
from iris360.names import PUBLISHED, REPOSITORY, published
from iris360.panorama import Panorama
from iris360.precision import choose, stored
from iris360.progress import LOG, phase, show_on_terminal
from iris360.recipe import REFERENCE_ONLY, TEMPLATE
from iris360.reference import Reference
from iris360.text.encoder import MAX_TOKENS, TAPS, TextEncoder
from iris360.text.enhancer import DEFAULT_ENHANCER, Enhancer
from iris360.text.prompt import compose
from iris360.text.writer import LocalWriter
from iris360.utils.loading import folder_bytes
from iris360.vae.autoencoder import Autoencoder
from iris360.vae.decoder import Decoder
from iris360.vae.references import ReferenceEncoder
from iris360.weights import BASE, BASE_REVISION, hub_bytes, hub_parts, locate

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from iris360.diffusion.conditioning import ReferenceTokens, TextTokens
    from iris360.few_step import FewStep
    from iris360.model.memory import MemoryPlan, MemoryProfile, Residence
    from iris360.names import ModelName, Variant
    from iris360.precision import Choice, Precision
    from iris360.recipe import Recipe
    from iris360.reference import ReferenceLike
    from iris360.text.enhancer import EnhancerConfig
    from iris360.text.prompt import Prompt
    from iris360.weights import Stored, WeightFolders

type Device = str | torch.device


@dataclass(frozen=True, slots=True, kw_only=True)
class Texts:
    """What a request adds to its caption before encoding: the sentence, the negative prompt and the guidance.

    Attributes:
        sentence: The no-people sentence, or "".
        negative: The negative prompt, or "".
        scale: The guidance scale.
        joint: Whether the request is guided jointly with its photographs.
        raw: Whether the caption is sent exactly as typed.
    """

    sentence: str
    negative: str
    scale: float
    joint: bool
    raw: bool


@dataclass(frozen=True, slots=True)
class EncodedTexts:
    """The encodings a request's guidance reads: the caption, and the empty and negative texts when it needs them."""

    positive: TextTokens
    empty: TextTokens | None
    away: TextTokens | None


class PanoramaModel(PromptWriting):
    """A model of the family: text and up to four photographs in, one 360-degree equirectangular panorama out.

    Use one of the subclasses (`DevBase`, `DevDistilled`, `DevFast`); they differ only in their weights and recipe.
    A model is a ``torch.nn.Module`` of four components: the text encoder, the reference encoder, the denoiser and
    the decoder. The transformer comes from the model's variant folder of the model repository; the text encoder,
    tokenizer, autoencoder and scheduler from the repository root, which every variant shares (`iris360.weights`).

    Args:
        weights: The model repository's id or a local copy of it; None loads the release repository.
        revision: Commit, branch or tag of the model repository; None uses the pinned revision.
        device: ``"auto"`` picks the fastest placement that fits the CUDA card and refuses, before any work, a
            request the card cannot hold (`memory` records the plan); otherwise ``"cuda"``, ``"cuda:N"``, ``"mps"``
            or ``"cpu"``, with every component there.
        text_encoder_device: Where the text encoder lives and runs, when not with the other components
            (``"cpu"``); with ``device="auto"``, the rest is placed around it.
        precision: ``"auto"`` (the default) reads the 8-bit weights on every card (full precision for ``base``,
            which has none); ``"int8"`` or ``"bf16"`` asks for one (`iris360.precision`).
        recipe: A variant of the class recipe (``dataclasses.replace(DevBase.RECIPE, cfg=4.0)``); it must agree
            with the weights' capability record.
        share: A model loaded from the same repository copy, on the same devices and not offloaded, whose text
            encoder and autoencoder this model reuses instead of loading its own. Neither model can then move them
            (`park_text_encoder`, `enable_model_cpu_offload`).
        enhancer: The prompt enhancer's settings (`iris360.text.enhancer`): the text encoder is then loaded whole, so
            that it also rewrites prompts by direction. None loads the text encoder alone and never rewrites.

    Raises:
        IncompatibleWeightsError: The weights are missing, incomplete or of another model, or could not be
            downloaded; the message says what to do.
        InvalidRequestError: ``device="auto"`` without a CUDA card, a card too small for any placement, a
            or a `share` that cannot be shared.

    Example:
        >>> from iris360 import DevDistilled
        >>> model = DevDistilled()  # doctest: +SKIP
        >>> model("a quiet alpine lake at dawn", seed=7).save("lake.png")  # doctest: +SKIP
    """

    NAME: ClassVar[ModelName]
    RECIPE: ClassVar[Recipe]
    MEMORY: ClassVar[MemoryProfile] = DEV_MEMORY
    folders: WeightFolders
    capabilities: Capabilities

    def __init__(  # noqa: PLR0913  keyword-only options of the public API
        self,
        weights: str | Path | None = None,
        *,
        revision: str | None = None,
        device: Device = "auto",
        text_encoder_device: Device | None = None,
        precision: Precision = "auto",
        recipe: Recipe | None = None,
        share: PanoramaModel | None = None,
        enhancer: EnhancerConfig | None = DEFAULT_ENHANCER,
    ) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        show_on_terminal()
        self.recipe = recipe or self.RECIPE
        self.writes = enhancer is not None
        choice = choose(precision, int8=self._variant().int8)
        plan: MemoryPlan | None = None
        if share is None:
            sizes, (home, encoder_home, plan) = self._read(
                choice, source=(weights, revision), device=device, encoder=text_encoder_device
            )
            with phase(f"autoencoder: {sizes.vae:.1f} GiB on {home}"):
                autoencoder = Autoencoder(self.folders.vae, device=home)
            with phase(f"text encoder: {sizes.encoder + sizes.writer:.1f} GiB on {encoder_home}"):
                self.text_encoder = TextEncoder(
                    self.folders.text_encoder, self.folders.tokenizer, device=encoder_home, writes=self.writes
                )
        else:
            self.folders, self.stored = self._locate(weights, revision, choice.stored), choice.stored
            sizes = self._sizes(self.folders, writes=self.writes)
            home = self._check_share(share, device, text_encoder_device)
            autoencoder, self.text_encoder = share.decoder.autoencoder, share.text_encoder
            share.shared = self.shared = True
            LOG.info("placement: text encoder and autoencoder shared with the %s already loaded", type(share).__name__)
        self.reference_encoder = ReferenceEncoder(
            autoencoder, limit=self.recipe.max_references, shapes=self.recipe.view_shapes
        )
        with phase(f"transformer of {self.folders.transformer.name}: {sizes.transformer:.1f} GiB on {home}"):
            self.denoiser = Denoiser(
                self.folders.transformer, self.folders.scheduler, device=home, text_width=self.text_encoder.width
            )
        self.decoder = Decoder(autoencoder)
        self.eval()
        if plan is not None:
            self._use(plan)
        self._serve(choice)
        self.enhancer = Enhancer(LocalWriter(self.text_encoder, enhancer), enhancer) if enhancer is not None else None

    @classmethod
    def from_pretrained(  # noqa: PLR0913  keyword-only options of the public API
        cls,
        weights: str | Path | None = None,
        *,
        revision: str | None = None,
        device: Device = "auto",
        text_encoder_device: Device | None = None,
        precision: Precision = "auto",
        recipe: Recipe | None = None,
        share: PanoramaModel | None = None,
        enhancer: EnhancerConfig | None = DEFAULT_ENHANCER,
    ) -> Self:
        """Load a model; the same as calling the class, named as Hugging Face libraries name it.

        Args:
            weights: The model repository's id or a local copy of it; None loads the release repository.
            revision: Commit, branch or tag of the model repository.
            device: ``"auto"``, ``"cuda"``, ``"cuda:N"``, ``"mps"`` or ``"cpu"``.
            text_encoder_device: Where the text encoder lives, when not with the other components.
            precision: ``"auto"``, ``"int8"`` or ``"bf16"``.
            recipe: A variant of the class recipe.
            share: A model whose text encoder and autoencoder this one reuses.
            enhancer: The prompt enhancer's settings, or None for none.

        Returns:
            The model, in evaluation mode.
        """
        return cls(
            weights,
            revision=revision,
            device=device,
            text_encoder_device=text_encoder_device,
            precision=precision,
            recipe=recipe,
            share=share,
            enhancer=enhancer,
        )

    @property
    def few_step(self) -> FewStep | None:
        """The weights' few-step declaration, or None."""
        return self.capabilities.few_step

    @override
    def __call__(self, prompt: str = "", *args: object, **kwargs: object) -> Panorama:
        """Generate one panorama; see `forward` for the arguments."""
        return cast("Panorama", super().__call__(prompt, *args, **kwargs))

    @torch.inference_mode()
    @override
    def forward(
        self,
        prompt: str = "",
        *,
        references: ReferenceLike | Sequence[ReferenceLike] = (),
        seed: int = 0,
        negative: str | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        width: int | None = None,
        raw_prompt: bool = False,
        no_people: bool = True,
        enhance: bool | None = None,
    ) -> Panorama:
        """Generate one panorama from a caption, photographs, or both.

        Args:
            prompt: The caption: what the place is, its things, materials and light. Empty with photographs alone.
            references: Up to four photographs of one place, in order; the first is placed straight ahead unless
                the caption names directions, which then set the heading.
            seed: Seed of the starting noise.
            negative: Negative prompt (guided model only); None uses the recipe's, ``""`` none.
            steps: Steps; None uses the recipe's. A few-step model takes no other number.
            cfg: Guidance scale (guided model only): the text scale of a text request, the joint scale of a request
                with photographs; None uses the recipe's.
            width: Output width (the height is half of it); None uses the recipe's. Only supported widths are taken.
            raw_prompt: Send the caption exactly as typed, without the template, the no-people sentence and the
                prompt enhancer.
            no_people: Place "No people are present anywhere in the space." in the caption, as the template does.
            enhance: Rewrite the caption by direction first (`iris360.text.enhancer`): None by the enhancer's rules
                (a caption alone, not one with photographs), True for any caption, False never.

        Returns:
            The panorama, with the caption sent on (`Panorama.prompt`) and notes on anything the request changed.

        Raises:
            InvalidRequestError: The request asks for something the model was not trained for; the message says
                what it takes instead.
        """
        recipe = self.recipe
        width = recipe.width if width is None else width
        steps = recipe.steps if steps is None else steps
        images = Reference.sequence(references)
        self._check_request(prompt, images, width=width, steps=steps)
        self._refuse_guidance(cfg, negative)
        LOG.info("request: %s, %d x %d, %d steps, seed %d", asked(prompt, len(images)), width, width // 2, steps, seed)
        calls, nodes = self._schedule(width, steps, references=bool(images))
        joint = recipe.joint_scale(len(images), caption=bool(prompt.strip())) if images else None
        scale = cfg if cfg is not None else joint if joint is not None else recipe.cfg
        if not math.isfinite(scale) or scale < 1:
            msg = "guidance scales start at 1 (1 is off)"
            raise InvalidRequestError(msg)
        if negative is None:
            negative = recipe.negative if scale > 1 or joint is not None else ""
        if negative and scale == 1 and joint is None:
            msg = "a negative prompt needs cfg > 1"
            raise InvalidRequestError(msg)
        texts = Texts(
            sentence=recipe.no_people if no_people else "",
            negative=negative,
            scale=scale,
            joint=joint is not None,
            raw=raw_prompt,
        )
        enhanced, (composed, encoded) = self._prompted(
            Asked(prompt, len(images), seed, enhance, raw_prompt),
            lambda sent: self._encode_text(sent.text, texts, references=bool(images)),
        )
        conditioning, tokens = self._condition(encoded, images, scale)
        with self._resident(self.denoiser), phase(f"denoised on {self.offload or self.denoiser.device}"):
            latents = self.denoiser(
                conditioning.to(self.denoiser.device),
                seed=seed,
                width=width,
                steps=calls,
                nodes=nodes,
                mu=recipe.flow_shift(width, references=bool(images)),
            )
        tiling = "tiled" if self.decoder.tiled else "whole"
        with self._resident(self.decoder), phase(f"decoded {width} x {width // 2}, {tiling}"):
            rgb = self.decoder(latents.to(self.decoder.device))
        notes = (*(tokens.notes if tokens is not None else ()), *composed.notes)
        return Panorama(rgb, latents.tokens, notes, prompt=enhanced)

    def forwards(
        self, photographs: int = 0, *, caption: bool = True, steps: int | None = None, width: int | None = None
    ) -> int:
        """Count the transformer forwards a request costs with the recipe's scales and negative prompt.

        The transformer forwards are nearly all of a request's time, so this is the number to price or schedule by.

        Args:
            photographs: Number of photographs.
            caption: Whether the request gives a caption (it changes the joint scale, not the count).
            steps: Steps; None uses the recipe's.
            width: Output width; None uses the recipe's.

        Returns:
            The number of forwards: for instance 100 for a text request to Dev base, 113 with photographs, 50 for
            Dev distilled and 8 for Dev fast.

        Example:
            >>> DevBase.RECIPE.steps  # doctest: +SKIP
            50
        """
        recipe = self.recipe
        width = recipe.width if width is None else width
        steps = recipe.steps if steps is None else steps
        calls, nodes = self._schedule(width, steps, references=photographs > 0)
        if nodes:
            return len(nodes)
        joint = recipe.joint_scale(photographs, caption=caption) if photographs else None
        if joint is None:
            return calls * (2 if recipe.cfg > 1 else 1)
        floor = recipe.joint_sigma_floor
        joined = self.denoiser.joint_calls(
            floor, steps=calls, width=width, mu=recipe.flow_shift(width, references=True)
        )
        per_joint = (2 if joint > 1 else 1) + (1 if recipe.negative else 0)
        per_floor = 1 + (1 if recipe.negative else 0)
        return joined * per_joint + (calls - joined) * per_floor

    def warm(self, widths: Sequence[int] = ()) -> None:
        """Run one short text request and one with a photograph, so a compiled model builds its kernels now.

        Args:
            widths: Output widths to warm; empty warms the recipe's default.

        Raises:
            InvalidRequestError: The model is not compiled.
        """
        if not self.denoiser.compiled:
            msg = "call compile() before warm()"
            raise InvalidRequestError(msg)
        photo = Image.new("RGB", (1024, 768))
        steps = self.recipe.steps if self.recipe.few_step else 1
        for width in widths or (self.recipe.width,):
            self("A quiet place.", width=width, steps=steps)
            self("A quiet place.", references=[photo], width=width, steps=steps)

    def _check_request(self, prompt: str, images: Sequence[ReferenceLike], *, width: int, steps: int) -> None:
        """Refuse a request the model or the card cannot take, before any work.

        Raises:
            InvalidRequestError: An unsupported width or step count, no input, too many photographs, or more than the
                card holds in the automatic placement.
        """
        self.denoiser.check(width, steps)
        self.recipe.check_width(width)
        if not prompt.strip() and not images:
            msg = "give a prompt, photographs, or both"
            raise InvalidRequestError(msg)
        if len(images) > self.recipe.max_references:
            msg = f"this model takes at most {self.recipe.max_references} photographs, got {len(images)}"
            raise InvalidRequestError(msg)
        if self.memory is None:
            return
        try:
            self.memory.check(len(images), width)
        except InvalidRequestError as refusal:
            if self.stored == "int8" or not self._variant().int8:
                raise
            msg = f"{refusal}; the 8-bit weights (precision='int8') leave more of the card to the request"
            raise InvalidRequestError(msg) from refusal

    def _encode_text(self, caption: str, texts: Texts, *, references: bool) -> tuple[Prompt, EncodedTexts]:
        """Compose the text the model receives and encode it and the guidance texts, where the encoder is now.

        Args:
            caption: The caption to send: the rewrite, or the prompt as typed.
            texts: The request's no-people sentence, negative prompt, scale and guidance.
            references: Whether the request carries photographs.

        Returns:
            The composed text, and its encodings with the empty and the negative texts the guidance needs.
        """
        composed = compose(
            caption,
            template=TEMPLATE,
            reference_only=REFERENCE_ONLY,
            references=references,
            raw=texts.raw,
            sentence=texts.sentence,
            count=self.text_encoder.count,
            limit=MAX_TOKENS,
        )
        encoder = self.text_encoder
        encoding = self.offload if encoder.device.type == "cpu" and self.offload else encoder.device
        with self._resident(encoder), phase(f"encoded the text on {encoding}"):
            positive = encoder(composed.text)
            empty = encoder("") if texts.joint else None
            # joint guidance reads a negative prompt only when there is one; text guidance always reads one ("" too)
            guided = bool(texts.negative) if texts.joint else texts.scale > 1
            away = encoder(texts.negative) if guided else None
        return composed, EncodedTexts(positive, empty, away)

    def _condition(
        self, encoded: EncodedTexts, images: Sequence[ReferenceLike], scale: float
    ) -> tuple[Conditioning, ReferenceTokens | None]:
        tokens = None
        if images:
            with self._resident(self.reference_encoder), phase(f"encoded {len(images)} photographs"):
                tokens = self.reference_encoder(images)
        guidance = None
        if encoded.empty is not None and self.recipe.negative_cfg is not None:
            guidance = JointGuidance(encoded.empty, scale, self.recipe.negative_cfg, self.recipe.joint_sigma_floor)
        return Conditioning(encoded.positive, encoded.away, tokens, 1.0 if guidance else scale, guidance), tokens

    def _schedule(self, width: int, steps: int, *, references: bool) -> tuple[int, tuple[int, ...]]:
        few = self.few_step
        if few is None:
            return steps, ()
        if steps != self.recipe.steps:
            raise InvalidRequestError(self.recipe.few_step_refusal())
        return few.schedule_steps, few.nodes(width, references=references)

    def _refuse_guidance(self, cfg: float | None, negative: str | None) -> None:
        if not self.recipe.guidance_distilled:
            return
        if (cfg is not None and cfg != 1) or negative:
            raise InvalidRequestError(self.recipe.distilled_refusal())

    @classmethod
    def memory_planner(
        cls,
        weights: str | Path | None = None,
        *,
        revision: str | None = None,
        precision: Precision = "auto",
        enhancer: bool = True,
    ) -> Planner:
        """Price this model's placements on any card without loading it: stored sizes and measured working sets.

        Args:
            weights: The model repository's id or a local copy of it; None reads the release repository.
            revision: Commit, branch or tag of the model repository.
            precision: ``"auto"`` prices the default weights (8-bit where published), ``"int8"`` the 8-bit ones,
                ``"bf16"`` the full-precision ones.
            enhancer: Price the prompt enhancer too (the default): the whole language model and its rewrite.

        Returns:
            The planner; ``plan(card_gib, width=3200, photographs=4)`` says where the model goes on a card, or why
            nothing fits.

        Example:
            >>> planner = DevFast.memory_planner("/models/iris-360")  # doctest: +SKIP
            >>> planner.plan(23.5, width=3200, photographs=4).describe()  # doctest: +SKIP
            'text encoder in host memory, tiled decode'
        """
        folders = cls._folders(weights, revision, stored(precision, int8=cls._variant().int8))
        return Planner(cls._sizes(folders, writes=enhancer), cls.MEMORY)

    @classmethod
    def _variant(cls) -> Variant:
        """Return the model's published variant.

        Raises:
            IncompatibleWeightsError: The model has no published variant.
        """
        variant = published(cls.NAME)
        if variant is None:
            msg = f"{cls.__name__} has no published variant in {REPOSITORY}"
            raise IncompatibleWeightsError(msg)
        return variant

    @classmethod
    def _folders(cls, weights: str | Path | None, revision: str | None, precision: Stored) -> WeightFolders:
        """Find the model's variant folder and the shared parts of a precision, downloading only those.

        Raises:
            IncompatibleWeightsError: The model has no published variant, or no 8-bit weights when they are asked for.
        """
        variant = cls._variant()
        if precision == "int8" and not variant.int8:
            eight = ", ".join(item.name for item in PUBLISHED if item.int8)
            msg = f"the 8-bit weights are published for {eight}, not for {variant.name}: load it with precision='bf16'"
            raise IncompatibleWeightsError(msg)
        return locate(weights if weights is not None else REPOSITORY, variant.folder, revision, precision)

    def _locate(self, weights: str | Path | None, revision: str | None, precision: Stored) -> WeightFolders:
        """Find the model's folders, and refuse a capability record that disagrees with the recipe.

        The record is checked before any tensor is read, so weights of another model fail at once.
        """
        folders = self._folders(weights, revision, precision)
        self.capabilities = Capabilities.read(folders.transformer)
        self.capabilities.check(self.recipe)
        self.capabilities.check_base(BASE, BASE_REVISION)
        return folders

    def _check_share(self, share: PanoramaModel, device: Device, text_encoder_device: Device | None) -> torch.device:
        """Refuse a model whose parts cannot be shared, and return the device of this model's transformer.

        Raises:
            InvalidRequestError: Another repository copy, an automatic placement, an offloaded model, other devices,
                or a prompt enhancer on one model only.
        """
        if share.folders.root.resolve() != self.folders.root.resolve() or share.stored != self.stored:
            msg = "a model shares parts only with a model loaded from the same repository copy, in the same precision"
            raise InvalidRequestError(msg)
        if share.writes != self.writes:
            msg = "a model shares its text encoder only with a model that has a prompt enhancer when it has one too"
            raise InvalidRequestError(msg)
        if device == "auto":
            msg = 'a model that shares parts needs an explicit device, not "auto"'
            raise InvalidRequestError(msg)
        if share.offload is not None:
            msg = "the model to share with keeps parts in host memory: load it without offload"
            raise InvalidRequestError(msg)
        home = torch.device(device)
        encoder_home = torch.device(text_encoder_device) if text_encoder_device is not None else home
        placed = (share.denoiser.device, share.text_encoder.device)
        if not (same_device(placed[0], home) and same_device(placed[1], encoder_home)):
            msg = f"load this model on the devices of the model it shares with: {placed}"
            raise InvalidRequestError(msg)
        return home

    def _read(
        self,
        choice: Choice,
        *,
        source: tuple[str | Path | None, str | None],
        device: Device,
        encoder: Device | None,
    ) -> tuple[Weights, tuple[torch.device, torch.device, MemoryPlan | None]]:
        """Find the folders of a choice, read their sizes and place them; a card too small is refused first."""
        if device == "auto":
            self._refuse_before_download(source, choice.stored)
        self.folders, self.stored = self._locate(*source, choice.stored), choice.stored
        sizes = self._sizes(self.folders, writes=self.writes)
        return sizes, self._placement(sizes, device, encoder)

    def _refuse_before_download(self, source: tuple[str | Path | None, str | None], precision: Stored) -> None:
        """Refuse a card that cannot hold even the transformer's requests, before downloading the weights.

        Priced from the Hub's list of files (`iris360.weights.hub_bytes`): the transformer and the autoencoder at their
        stored size, the text encoder left out. That is less than any placement needs, so a card that fits is never
        refused here; one that does not is refused at once instead of after a download of the full weights.

        Raises:
            InvalidRequestError: The card is too small for the transformer alone; the message says what fits.
        """
        weights, revision = source
        parts = hub_parts(weights if weights is not None else REPOSITORY, self._variant().folder, revision, precision)
        if parts is None or not torch.cuda.is_available():
            return
        sizes = hub_bytes(parts)
        if sizes is None:
            return
        least = Weights(transformer=sizes[0] / GIB, vae=sizes[1] / GIB, encoder=0.0)
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / GIB
        planner = Planner(least, self.MEMORY)
        need = planner.smallest(width=max(self.recipe.widths), photographs=0)
        if need > total:
            msg = (
                f"this card has {total:.1f} GiB and {parts.transformer}/ needs more than {need:.1f} GiB for a prompt "
                f"alone (a card of {card_for(need)} GB or more): refused before downloading it; "
                + (
                    "the 8-bit weights of dev and fast fit smaller cards"
                    if precision == "bf16"
                    else "use a larger card"
                )
            )
            raise InvalidRequestError(msg)

    def _placement(
        self, sizes: Weights, device: Device, text_encoder_device: Device | None
    ) -> tuple[torch.device, torch.device, MemoryPlan | None]:
        """Return the transformer's and the text encoder's devices, and the automatic plan (None when set by hand).

        Raises:
            InvalidRequestError: ``device="auto"`` without a CUDA card, or a card too small for any placement.
        """
        encoder = torch.device(text_encoder_device) if text_encoder_device is not None else None
        if device != "auto":
            home = torch.device(device)
            LOG.info("placement: set by hand: transformer on %s, text encoder on %s", home, encoder or home)
            return home, encoder or home, None
        if not torch.cuda.is_available():
            msg = 'device="auto" needs a CUDA card; pass device="mps" or device="cpu"'
            raise InvalidRequestError(msg)
        gpu, cpu = torch.device("cuda", torch.cuda.current_device()), torch.device("cpu")
        residences: tuple[Residence, ...] = RESIDENCES
        if encoder is not None:
            residences = ("gpu",) if same_device(gpu, encoder) else ("host",)
        properties = torch.cuda.get_device_properties(gpu)
        try:
            plan = Planner(sizes, self.MEMORY).plan(
                properties.total_memory / GIB,
                width=max(self.recipe.widths),
                photographs=self.recipe.max_references,
                residences=residences,
            )
        except InvalidRequestError as refusal:
            if self.stored == "int8" or not self._variant().int8:
                raise
            msg = f"{refusal}. The 8-bit weights take about half the memory: load them with precision='int8'"
            raise InvalidRequestError(msg) from refusal
        LOG.info("placement: %s", plan.reason(properties.name))
        homes = {"gpu": (gpu, gpu), "parked": (gpu, cpu), "host": (gpu, encoder or cpu), "offload": (cpu, cpu)}
        return (*homes[plan.residence], plan)

    @staticmethod
    def _sizes(folders: WeightFolders, *, writes: bool) -> Weights:
        """Read the GiB of the stored weights of each component, without reading the tensors.

        Args:
            folders: The model's folders.
            writes: Whether the text encoder is loaded whole, for the prompt enhancer.

        Returns:
            The sizes; `Weights.writer` holds what the whole language model adds to the cut encoder.
        """
        text = folders.text_encoder
        _, kept = TextEncoder.kept_tensors(text, max(TAPS))
        cut = TextEncoder.loaded_bytes(text)
        return Weights(
            transformer=folder_bytes(folders.transformer) / GIB,
            vae=folder_bytes(folders.vae) / GIB,
            encoder=cut / GIB,
            widening=max(int8.widest(folders.transformer), int8.widest(text, keep=kept)) / GIB,
            writer=(TextEncoder.loaded_bytes(text, writes=True) - cut) / GIB if writes else 0.0,
            writer_widening=int8.widest(text) / GIB if writes else 0.0,
        )

    def _use(self, plan: MemoryPlan) -> None:
        """Apply an automatic plan, then keep it to check each request against the card."""
        if plan.residence == "parked":
            self.park_text_encoder()
        if plan.residence == "offload":
            self.enable_model_cpu_offload()
        if plan.tiled:
            self.enable_vae_tiling()
        self.memory = plan


def asked(prompt: str, photographs: int) -> str:
    """Name what a request gives, such as ``"a prompt and 2 photographs"``."""
    parts = (["a prompt"] if prompt.strip() else []) + ([f"{photographs} photographs"] if photographs else [])
    return " and ".join(parts)


def same_device(placed: torch.device, asked: torch.device) -> bool:
    """Whether a device a tensor is on is the device asked for (``cuda`` matches ``cuda:0``)."""
    # torch types `device.index` as an int, but it is None for a device asked without an index.
    return placed.type == asked.type and (":" not in str(asked) or placed == asked)
