"""The pipeline loads a published variant by name and passes a request to its model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from PIL import Image

from iris360 import Iris360Pipeline
from iris360.errors import InvalidRequestError
from iris360.model import DevBase, DevDistilled, DevFast
from iris360.names import REPOSITORY
from tests.hub import fake_hub
from tests.tiny import WIDTH, relinked

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.panorama import Panorama

PHOTO = Image.new("RGB", (300, 200), "red")

pytestmark = pytest.mark.usefixtures("tiny_recipes")


def test_the_default_variant_takes_a_caption_photographs_or_both(repository: Path, tmp_path: Path) -> None:
    """The default variant takes a caption photographs or both."""
    pipeline = Iris360Pipeline.from_pretrained(repository, device="cpu")
    assert pipeline.variant.name == "dev"
    assert isinstance(pipeline.model, DevDistilled)
    requests = ({"prompt": "a harbour at dusk"}, {"images": [PHOTO]}, {"prompt": "a harbour", "images": PHOTO})
    panoramas: list[Panorama] = [pipeline(**request, seed=1, steps=1) for request in requests]
    assert all((panorama.width, panorama.height) == (WIDTH, WIDTH // 2) for panorama in panoramas)
    with Image.open(panoramas[-1].save(tmp_path / "harbour")) as image:
        assert image.format == "PNG"
        assert image.size == (WIDTH, WIDTH // 2)
        assert "GPano:ProjectionType>equirectangular" in image.info["XML:com.adobe.xmp"]
    with pytest.raises(InvalidRequestError, match="variant 'base'"):
        pipeline("a harbour", cfg=4.5)


def test_the_fast_variant_takes_only_its_eight_steps(repository: Path) -> None:
    """The fast variant takes only its eight steps."""
    pipeline = Iris360Pipeline.from_pretrained(repository, variant="fast", device="cpu")
    assert isinstance(pipeline.model, DevFast)
    assert pipeline.model.forwards() == 8
    assert pipeline("", images=[PHOTO, PHOTO], seed=2).notes
    with pytest.raises(InvalidRequestError, match="takes no other number of steps"):
        pipeline("a lake", steps=4)


def test_the_base_variant_takes_a_guidance_scale_and_a_negative_prompt(repository: Path) -> None:
    """The base variant takes a guidance scale and a negative prompt."""
    pipeline = Iris360Pipeline.from_pretrained(repository, variant="base", device="cpu")
    assert isinstance(pipeline.model, DevBase)
    assert pipeline.model.forwards() == 100
    guided = pipeline("a lake", seed=3, steps=1, cfg=4.5)
    unguided = pipeline("a lake", seed=3, steps=1, cfg=4.5, negative="")
    assert not torch.equal(guided.rgb, unguided.rgb)


def test_a_variant_that_is_not_published_is_refused(repository: Path) -> None:
    """A variant that is not published is refused."""
    with pytest.raises(InvalidRequestError, match="the published variants are dev, fast, base"):
        Iris360Pipeline.from_pretrained(repository, variant="nonexistent", device="cpu")


def test_the_repository_id_fetches_one_variant_folder_and_the_shared_parts(
    monkeypatch: pytest.MonkeyPatch, repository: Path
) -> None:
    """The repository id fetches one variant folder and the shared parts: the default, 8-bit ones."""
    calls = fake_hub(monkeypatch, {REPOSITORY: repository})
    pipeline = Iris360Pipeline.from_pretrained(variant="fast", revision="v1", device="cpu")
    shared = ["tokenizer/*", "vae/*", "scheduler/*"]
    assert calls == [(REPOSITORY, "v1", ["Iris-360-fast-int8/*", "text_encoder-int8/*", *shared])]
    assert pipeline("a lake at dawn", seed=3).width == WIDTH


def test_two_variants_share_one_text_encoder_and_autoencoder(repository: Path) -> None:
    """Two variants share one text encoder and autoencoder."""
    dev = Iris360Pipeline.from_pretrained(repository, device="cpu")
    fast = Iris360Pipeline.from_pretrained(repository, variant="fast", device="cpu", share=dev)
    alone = Iris360Pipeline.from_pretrained(repository, variant="fast", device="cpu")
    assert fast.model.text_encoder is dev.model.text_encoder
    assert fast.model.decoder.autoencoder is dev.model.decoder.autoencoder
    assert torch.equal(fast("a lake", seed=4).rgb, alone("a lake", seed=4).rgb)
    for pipeline in (dev, fast):
        with pytest.raises(InvalidRequestError, match="shares its text encoder"):
            pipeline.model.enable_model_cpu_offload("cuda")


def test_parts_are_shared_only_between_explicit_placements_of_one_copy(repository: Path, tmp_path: Path) -> None:
    """Parts are shared only between explicit placements of one copy."""
    dev = Iris360Pipeline.from_pretrained(repository, device="cpu")
    with pytest.raises(InvalidRequestError, match="explicit device"):
        Iris360Pipeline.from_pretrained(repository, variant="fast", share=dev)
    copy = relinked(tmp_path / "copy", repository, {})
    with pytest.raises(InvalidRequestError, match="same repository copy"):
        Iris360Pipeline.from_pretrained(copy, variant="fast", device="cpu", share=dev)
