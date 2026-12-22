"""The prompt enhancer: when it rewrites, its one call to the writer, and how the model sends the rewrite on."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from PIL import Image

from iris360.errors import InvalidRequestError
from iris360.model import DevFast
from iris360.text.encoder import TextEncoder
from iris360.text.enhancer import EMPTY, IN_ENGLISH, EnhancedPrompt, Enhancer, EnhancerConfig
from iris360.text.writer import LocalWriter
from tests.answers import VALID, Scripted
from tests.tiny import TINY_FAST

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.diffusion.conditioning import TextTokens
    from iris360.model import DevDistilled

PHOTO = Image.new("RGB", (192, 128), "gray")


def test_a_short_prompt_is_rewritten_and_the_result_says_how() -> None:
    """A short prompt is rewritten in one call: the system prompt, and the prompt as typed in the request."""
    writer = Scripted(VALID)
    result = Enhancer(writer)("a quiet  lake", seed=7)
    assert result == EnhancedPrompt("a quiet  lake", VALID, rewritten=True, reason=result.reason)
    assert result.reason == "rewritten by direction"
    assert len(writer.calls) == 1
    assert result.text.startswith("A quiet lake on a clear day")
    system, request, seed = writer.calls[0]
    assert "Underfoot" in system
    assert (request, seed) == (f"Request: a quiet lake\n\n{IN_ENGLISH}", 7)
    assert IN_ENGLISH == "Write the description of this place in English."


@pytest.mark.parametrize(
    ("prompt", "enhance", "raw", "reason"),
    [
        ("", None, False, "no prompt to rewrite"),
        ("", True, False, "no prompt to rewrite"),
        ("a quiet lake", False, False, "the prompt enhancer is off for this request"),
        ("a quiet lake", None, True, "a raw prompt is sent exactly as typed"),
        ("a fireplace behind me", None, False, "the prompt comes with photographs, which the writer cannot see"),
    ],
)
def test_prompts_the_rules_keep_are_sent_as_typed_without_asking_the_writer(
    prompt: str, enhance: bool | None, raw: bool, reason: str
) -> None:
    """Photographs alone, a call that turns it off, a raw prompt and a prompt with photographs are sent as typed."""
    writer = Scripted()
    result = Enhancer(writer)(prompt, seed=0, photographs=2, enhance=enhance, raw=raw)
    assert (result.text, result.rewritten) == (prompt, False)
    assert result.reason.startswith(reason)
    assert writer.calls == []


def test_every_prompt_is_rewritten_unless_a_word_limit_is_set() -> None:
    """Every prompt is rewritten by default; with keep_words set, a longer one is kept unless the call asks."""
    long = " ".join(["word"] * 120)
    assert Enhancer(Scripted(VALID))(long, seed=0).rewritten
    limited = Enhancer(Scripted(VALID), EnhancerConfig(keep_words=100))
    assert limited(long, seed=0).reason == "a prompt of 120 words is the user's own description (from 100 words)"
    assert limited(long, seed=0, enhance=True).rewritten


def test_the_first_answer_is_sent_whatever_it_says_and_an_empty_one_keeps_the_prompt() -> None:
    """The writer is called once and its answer is sent as written; only an empty answer sends the prompt as typed."""
    writer = Scripted("Sure! Here is a lake.")
    result = Enhancer(writer)("a quiet lake", seed=3)
    assert (result.rewritten, result.text, result.reason) == (True, "Sure! Here is a lake.", "rewritten by direction")
    assert [seed for _, _, seed in writer.calls] == [3]
    empty = Enhancer(Scripted("  \n "))("a quiet lake", seed=3)
    assert (empty.rewritten, empty.text, empty.reason) == (False, "a quiet lake", EMPTY)


def test_the_request_says_how_many_photographs_come_with_it() -> None:
    """A prompt with photographs is rewritten when the call asks, and the request says how many come with it."""
    writer = Scripted(VALID)
    Enhancer(writer)("the same lake at night", seed=0, photographs=2, enhance=True)
    assert writer.calls[0][1].startswith("Request: the same lake at night\nIt comes with 2 photographs of the place.\n")


def test_settings_that_cannot_work_are_refused() -> None:
    """Settings that cannot work are refused."""
    with pytest.raises(InvalidRequestError):
        EnhancerConfig(keep_words=0)
    with pytest.raises(InvalidRequestError):
        EnhancerConfig(max_new_tokens=0)
    with pytest.raises(InvalidRequestError):
        EnhancerConfig(temperature=0.0)


def test_the_model_sends_the_rewrite_on_and_the_panorama_carries_it(
    fast: DevFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model encodes the rewrite, and the panorama carries it; photographs alone never reach the writer."""
    monkeypatch.setattr(LocalWriter, "write", lambda _self, _system, _request, *, seed: VALID)  # noqa: ARG005  stub
    encoded: list[str] = []
    original = fast.text_encoder.forward

    def spy(text: str) -> TextTokens:
        encoded.append(text)
        return original(text)

    monkeypatch.setattr(fast.text_encoder, "forward", spy)
    panorama = fast("a quiet lake", seed=1)
    assert panorama.prompt is not None
    assert panorama.prompt.rewritten
    assert "Ahead, a small boat of red wood" in encoded[0]
    alone = fast(references=[PHOTO], seed=1).prompt
    assert alone is not None
    assert (alone.rewritten, alone.reason) == (False, "no prompt to rewrite")
    assert not fast("a quiet lake", seed=1, enhance=False).prompt.rewritten  # type: ignore[union-attr]


def test_a_model_without_the_enhancer_loads_the_cut_encoder_and_refuses_a_rewrite(
    repository: Path, distilled: DevDistilled
) -> None:
    """A model loaded without the enhancer holds the cut encoder alone, refuses enhance=True and shares only alike."""
    plain = DevFast(repository, device="cpu", recipe=TINY_FAST, enhancer=None)
    assert plain.text_encoder.language is None
    assert distilled.text_encoder.language is not None
    kept = plain("a quiet lake", seed=0).prompt
    assert kept is not None
    assert kept.reason == "the prompt enhancer is not loaded"
    with pytest.raises(InvalidRequestError, match="loaded without the prompt enhancer"):
        plain("a quiet lake", enhance=True)
    with pytest.raises(InvalidRequestError, match="prompt enhancer when it has one too"):
        DevFast(repository, device="cpu", recipe=TINY_FAST, share=distilled, enhancer=None, precision="bf16")


def test_the_whole_language_model_encodes_bit_for_bit_as_the_cut_one(repository: Path) -> None:
    """The cut view of the whole language model encodes bit for bit as the cut backbone, holding its layers once."""
    folder, tokenizer, cpu = repository / "text_encoder", repository / "tokenizer", torch.device("cpu")
    whole = TextEncoder(folder, tokenizer, device=cpu, writes=True)
    cut = TextEncoder(folder, tokenizer, device=cpu)
    for text in ("A quiet lake at dawn.", "A bakery with a sign that says FRESH BREAD."):
        assert torch.equal(whole(text).embeds, cut(text).embeds)
    assert whole.language is not None
    assert whole.model.get_submodule("layers.3") is whole.language.get_submodule("model.layers.3")
    assert TextEncoder.loaded_bytes(folder, writes=True) > TextEncoder.loaded_bytes(folder)


@pytest.mark.real_writer
def test_the_local_writer_is_seeded_and_leaves_the_random_state_alone(repository: Path) -> None:
    """The local writer gives the same text for the same seed, and leaves the caller's random state as it was."""
    encoder = TextEncoder(
        repository / "text_encoder", repository / "tokenizer", device=torch.device("cpu"), writes=True
    )
    writer = LocalWriter(encoder, EnhancerConfig(max_new_tokens=12))
    state = torch.random.get_rng_state()
    first = writer.write("Describe.", "Request: a lake\nDescription:", seed=5)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert writer.write("Describe.", "Request: a lake\nDescription:", seed=5) == first
    plain = TextEncoder(repository / "text_encoder", repository / "tokenizer", device=torch.device("cpu"))
    with pytest.raises(InvalidRequestError, match="without its language model"):
        LocalWriter(plain, EnhancerConfig())


def test_a_rewrite_shorter_than_the_typed_prompt_says_so() -> None:
    """A rewrite with fewer words than the prompt as typed says it shortened it, with both counts."""
    long = " ".join(["stone"] * 400)
    result = Enhancer(Scripted(VALID))(long, seed=0)
    words = len(VALID.split())
    assert result.rewritten
    assert result.reason == f"rewritten by direction; shortened from 400 words to {words}"
    assert "shortened" not in Enhancer(Scripted(VALID))("a quiet lake", seed=0).reason
