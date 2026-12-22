"""The package reproduces the pinned diffusers pipeline bit for bit on the same modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from PIL import Image
from transformers import AutoTokenizer

from iris360.diffusion.conditioning import Conditioning
from iris360.recipe import REFERENCE_ONLY, TEMPLATE
from iris360.reference import Reference
from iris360.text.prompt import apply_template
from iris360.utils import latents
from tests.tiny import SHAPES

if TYPE_CHECKING:
    from pathlib import Path

    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    from iris360.model import DevBase

PROMPT = "a quiet alpine lake at dawn"
CPU = torch.device("cpu")


def pipeline_for(model: DevBase, repository: Path) -> Flux2KleinPipeline:
    """Return diffusers' pipeline over the same tiny modules as the model."""
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(repository / "scheduler"))
    return Flux2KleinPipeline(
        scheduler=scheduler,
        vae=model.decoder.autoencoder.vae,
        transformer=model.denoiser.transformer,
        text_encoder=cast("Qwen3ForCausalLM", model.text_encoder.model),
        tokenizer=AutoTokenizer.from_pretrained(repository / "tokenizer"),
        is_distilled=False,
    )


def photograph(seed: int, width: int, height: int) -> Image.Image:
    """Return a random photograph of the given size."""
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8))


@pytest.mark.parametrize("prompt", [PROMPT, "", "word " * 600])
def test_the_text_encoder_reproduces_the_pipelines_prompt_embeddings(
    base: DevBase, repository: Path, prompt: str
) -> None:
    """The text encoder reproduces the pipelines prompt embeddings."""
    pipeline = pipeline_for(base, repository)
    base.text_encoder.cache.clear()
    with torch.inference_mode():
        ours = base.text_encoder(prompt)
        embeds, ids = pipeline.encode_prompt([prompt], device=CPU, max_sequence_length=512)
    assert torch.equal(ours.embeds, embeds)
    assert torch.equal(ours.ids, ids)
    assert ours.embeds.dtype == torch.bfloat16
    assert tuple(ours.embeds.shape[:2]) == (1, 512)


def test_the_reference_encoder_reproduces_the_pipelines_image_latents(base: DevBase, repository: Path) -> None:
    """The reference encoder reproduces the pipelines image latents."""
    pipeline = pipeline_for(base, repository)
    images = [photograph(0, 400, 300), photograph(1, 300, 420)]
    with torch.inference_mode():
        ours = base.reference_encoder(images)
        pixels = [Reference.conformed(image, SHAPES).pixels for image in images]
        tokens, ids = pipeline.prepare_image_latents(
            images=pixels, batch_size=1, generator=torch.Generator(), device=CPU, dtype=torch.float32
        )
    assert ours is not None
    assert ours.shapes == ((128, 192), (192, 128))
    assert torch.equal(ours.tokens, tokens.to(torch.bfloat16))
    assert torch.equal(ours.ids, ids)
    assert ours.ids[0, 0, 0] == 10
    assert ours.ids[0, -1, 0] == 20


def test_the_token_geometry_matches_the_pipeline() -> None:
    """The token geometry matches the pipeline."""
    x = torch.randn(1, 32, 8, 12)
    patched = latents.patchify(x)
    assert torch.equal(patched, Flux2KleinPipeline._patchify_latents(x))
    assert torch.equal(latents.unpatchify(patched), x)
    packed = latents.pack(patched)
    assert torch.equal(packed, Flux2KleinPipeline._pack_latents(patched))
    assert torch.equal(latents.unpack(packed, 4, 6), patched)
    assert torch.equal(latents.latent_ids(4, 6), Flux2KleinPipeline._prepare_latent_ids(patched))
    assert torch.equal(latents.text_ids(7), Flux2KleinPipeline._prepare_text_ids(torch.zeros(1, 7, 3)))
    shapes = [(4, 6), (3, 5)]
    expected = Flux2KleinPipeline._prepare_image_ids([torch.zeros(1, 128, h, w) for h, w in shapes])
    assert torch.equal(latents.reference_ids(shapes), expected)
    assert latents.grid(3200) == (100, 202)
    assert latents.grid(1024) == (32, 66)


@pytest.mark.parametrize("cfg", [4.0, 1.0])
def test_the_denoiser_reproduces_the_pipelines_latents(base: DevBase, repository: Path, cfg: float) -> None:
    """The denoiser reproduces the pipelines latents."""
    pipeline = pipeline_for(base, repository)
    text = apply_template(PROMPT, TEMPLATE, REFERENCE_ONLY, raw=False)
    with torch.inference_mode():
        positive = base.text_encoder(text)
        negative = base.text_encoder("") if cfg > 1 else None
        ours = base.denoiser(Conditioning(positive, negative, None, cfg), seed=11, width=1024, steps=3)
        native = pipeline(
            prompt=text,
            height=512,
            width=1024 + 32,
            num_inference_steps=3,
            guidance_scale=cfg,
            generator=torch.Generator(device="cpu").manual_seed(11),
            output_type="latent",
            max_sequence_length=512,
            return_dict=False,
        )[0]
    assert isinstance(native, torch.Tensor)
    assert tuple(native.shape) == (1, 32, 64, 132)
    assert torch.equal(native, denormalized(pipeline, ours.tokens))


def denormalized(pipeline: Flux2KleinPipeline, tokens: torch.Tensor) -> torch.Tensor:
    """What the pipeline returns for output_type='latent': unpacked, batch-norm statistics undone, unpatchified."""
    ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros(1, 128, 32, 66, dtype=tokens.dtype))
    grid = torch.stack(list(pipeline._unpack_latents_with_ids(tokens, ids, 32, 66)))
    bn = pipeline.vae.bn
    deviation = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + bn.eps).to(grid.dtype)
    mean = bn.running_mean.view(1, -1, 1, 1).to(grid.dtype)
    result: torch.Tensor = Flux2KleinPipeline._unpatchify_latents(grid * deviation + mean)
    return result
