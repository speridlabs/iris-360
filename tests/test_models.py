"""The three models load from a repository copy, sample, share parts, and refuse what they were not trained for."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
import torch
from PIL import Image

from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.model import DevBase, DevDistilled, DevFast, PanoramaModel
from iris360.model.memory import MemoryProfile, Planner, Weights
from iris360.names import VARIANTS, published
from tests.tiny import TINY_BASE, TINY_DISTILLED, TINY_FAST, WIDTH, relinked

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from torch.utils.hooks import RemovableHandle

    from iris360.recipe import Recipe

PHOTO = Image.new("RGB", (300, 200), "red")


type Counter = Callable[[PanoramaModel], list[int]]


@pytest.fixture
def counted() -> Iterator[Counter]:
    """Count the transformer forwards of a model for the duration of a test."""
    handles: list[RemovableHandle] = []

    def count(model: PanoramaModel) -> list[int]:
        calls = [0]
        hook = model.denoiser.transformer.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
        handles.append(hook)
        return calls

    yield count
    for handle in handles:
        handle.remove()


def test_the_base_guides_text_with_two_forwards_a_step(base: DevBase, counted: Counter) -> None:
    """The base guides text with two forwards a step."""
    count = counted(base)
    panorama = base("a harbour at dusk", seed=1, steps=2)
    assert count[0] == 4
    assert tuple(panorama.rgb.shape) == (WIDTH // 2, WIDTH, 3)
    assert panorama.rgb.dtype == torch.float32
    assert float(panorama.rgb.min()) >= 0
    assert float(panorama.rgb.max()) <= 1
    assert panorama.width == WIDTH
    assert panorama.height == WIDTH // 2
    assert panorama.notes == ()


def test_the_base_guides_photographs_jointly_above_the_floor(base: DevBase, counted: Counter) -> None:
    """The base guides photographs jointly above the floor."""
    count = counted(base)
    panorama = base("", references=[PHOTO], seed=1, steps=4)
    assert count[0] == base.forwards(1, caption=False, steps=4)
    assert any("conformed from 300 x 200" in note for note in panorama.notes)


def test_the_published_recipes_cost_their_documented_forwards(repository: Path) -> None:
    """The published recipes cost their documented forwards."""
    model = DevBase(repository, device="cpu")
    assert model.forwards() == 100
    assert model.forwards(1) == 113
    assert model.forwards(4, caption=False) == 113


def test_the_distilled_model_runs_one_forward_a_step(distilled: DevDistilled, counted: Counter) -> None:
    """The distilled model runs one forward a step."""
    count = counted(distilled)
    distilled("a harbour at dusk", seed=3, steps=2)
    distilled("", references=[PHOTO, PHOTO], seed=3, steps=2)
    assert count[0] == 4
    assert distilled.forwards(2, steps=2) == 2


@pytest.mark.parametrize("guided", [{"cfg": 3.5}, {"negative": "blur"}])
def test_the_distilled_models_refuse_guidance_and_name_the_base(
    distilled: DevDistilled, fast: DevFast, guided: dict[str, Any]
) -> None:
    """The distilled models refuse guidance and name the base."""
    for model in (distilled, fast):
        with pytest.raises(InvalidRequestError, match=r"variant 'base' \(dev-base\) takes both"):
            model("a harbour", **guided)


def test_the_fast_model_runs_eight_calls_and_refuses_other_steps(fast: DevFast, counted: Counter) -> None:
    """The fast model runs eight calls and refuses other steps."""
    count = counted(fast)
    fast("a harbour at dusk", seed=5)
    fast("", references=[PHOTO], seed=5)
    assert count[0] == 16
    assert fast.forwards() == 8
    with pytest.raises(InvalidRequestError, match=r"variant 'dev' \(dev-distilled\) takes any number of steps"):
        fast("a harbour", steps=4)


def test_a_seed_reproduces_its_panorama_and_another_seed_does_not(distilled: DevDistilled) -> None:
    """A seed reproduces its panorama and another seed does not."""
    first, again = (distilled("a quiet lake", seed=11, steps=2) for _ in range(2))
    other = distilled("a quiet lake", seed=12, steps=2)
    assert torch.equal(first.rgb, again.rgb)
    assert not torch.equal(first.rgb, other.rgb)


@pytest.mark.parametrize(
    ("request_", "refusal"),
    [
        ({"prompt": ""}, "give a prompt, photographs, or both"),
        ({"prompt": "a lake", "width": 2048}, "makes 1024 x 512 only"),
        ({"prompt": "a lake", "width": 1000}, "multiple of 32"),
        ({"prompt": "a lake", "steps": 0}, r"steps is an integer in \[1, 200\]"),
        ({"prompt": "", "references": [PHOTO] * 5}, "at most 4 photographs"),
    ],
)
def test_requests_outside_the_training_are_refused(
    distilled: DevDistilled, request_: dict[str, Any], refusal: str
) -> None:
    """Requests outside the training are refused."""
    with pytest.raises(InvalidRequestError, match=refusal):
        distilled(**request_)


def test_the_base_refuses_a_negative_prompt_without_guidance(base: DevBase) -> None:
    """The base refuses a negative prompt without guidance."""
    with pytest.raises(InvalidRequestError, match="needs cfg > 1"):
        base("a lake", cfg=1.0, negative="blur", steps=1)
    with pytest.raises(InvalidRequestError, match="start at 1"):
        base("a lake", cfg=0.5, steps=1)


@dataclass(frozen=True, slots=True)
class Mixed:
    """A model class given another variant's weights, and the refusal that must follow."""

    cls: type[PanoramaModel]
    recipe: Recipe
    weights: str
    refusal: str


@pytest.mark.parametrize(
    "case",
    [
        Mixed(DevBase, TINY_BASE, "dev", "guidance-distilled and the recipe samples them with guidance"),
        Mixed(DevDistilled, TINY_DISTILLED, "base", "guided"),
        Mixed(DevDistilled, TINY_DISTILLED, "fast", "8 calls"),
        Mixed(DevFast, TINY_FAST, "dev", "declare no few-step nodes"),
    ],
)
def test_weights_of_another_model_are_refused(case: Mixed, repository: Path, tmp_path: Path) -> None:
    """Weights of another model are refused."""
    # The class's own folder of this copy holds another variant's weights.
    own = published(case.cls.NAME)
    assert own is not None
    mixed = relinked(tmp_path / "mixed", repository, {own.folder: VARIANTS[case.weights].folder})
    with pytest.raises(IncompatibleWeightsError, match=case.refusal):
        case.cls(mixed, device="cpu", recipe=case.recipe, precision="bf16")


def test_auto_placement_needs_a_cuda_card(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto placement needs a CUDA card."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(InvalidRequestError, match="needs a CUDA card"):
        DevBase(repository)


def test_missing_weights_are_refused_before_any_download(tmp_path: Path) -> None:
    """Missing weights are refused before any download."""
    with pytest.raises(IncompatibleWeightsError, match="neither a folder nor a Hugging Face repository id"):
        DevBase(tmp_path / "nowhere" / "at" / "all")


def test_precision_is_fixed(distilled: DevDistilled) -> None:
    """Precision is fixed."""
    with pytest.raises(Exception, match="precision is fixed"):
        distilled.half()
    with pytest.raises(Exception, match="move devices only"):
        distilled.to(torch.float16)
    assert distilled.precision.stored == "bf16"
    assert distilled.precision.reason == "bf16 (precision='bf16')"


TOY_PLANNER = Planner(
    Weights(transformer=0.0, vae=0.0, encoder=0.0),
    MemoryProfile(
        denoise={WIDTH: 1.0}, photograph=1.0, encode=0.0, decode={WIDTH: 3.5}, tiled_decode=0.0, margin=0.0, rewrite=0.0
    ),
)
"""A planner where a request needs one GiB and one more per photograph, and a whole decode 3.5 GiB."""


def test_the_automatic_plan_refuses_what_the_card_cannot_hold_before_any_work(
    fast: DevFast, counted: Counter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The automatic plan refuses what the card cannot hold, before any work."""
    plan = TOY_PLANNER.priced("host", tiled=True, total=3.0, width=WIDTH, limit=4)
    monkeypatch.setattr(fast, "memory", plan)
    count = counted(fast)
    with pytest.raises(InvalidRequestError, match=r"needs 4\.0 GiB .* send at most 2 photographs here"):
        fast("a room", references=[PHOTO] * 3)
    assert count[0] == 0
    fast("a room", references=[PHOTO] * 2)
    assert count[0] == fast.forwards(2)


def test_the_controls_price_the_automatic_plan_again(fast: DevFast, monkeypatch: pytest.MonkeyPatch) -> None:
    """The controls price the automatic plan again when they move the model."""
    monkeypatch.setattr(fast, "memory", TOY_PLANNER.priced("host", tiled=True, total=3.0, width=WIDTH, limit=4))
    whole = fast.disable_vae_tiling().memory
    assert whole is not None
    assert (whole.tiled, whole.photographs) == (False, 0)
    tiled = fast.enable_vae_tiling().memory
    assert tiled is not None
    assert (tiled.tiled, tiled.photographs) == (True, 2)
    fast.disable_vae_tiling()
    assert fast.disable_model_cpu_offload().memory is None


def test_tiling_and_offload_switches(distilled: DevDistilled) -> None:
    """Tiling and offload switches."""
    assert distilled.enable_vae_tiling().decoder.tiled
    assert not distilled.disable_vae_tiling().decoder.tiled
    with pytest.raises(InvalidRequestError, match="CUDA card"):
        distilled.enable_model_cpu_offload("cpu")
    with pytest.raises(InvalidRequestError, match="CUDA card"):
        distilled.park_text_encoder("cpu")
    with pytest.raises(InvalidRequestError, match="compile"):
        distilled.warm()
