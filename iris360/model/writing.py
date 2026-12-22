"""The prompt enhancer's place in a model: when a caption is rewritten, and where the language model writes."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from logging import INFO, WARNING
from typing import TYPE_CHECKING

import torch

from iris360.errors import InvalidRequestError
from iris360.model.controls import MemoryControls
from iris360.model.residency import can_pin, host_tensors, pin_tensors, restore_tensors, tensor_bytes
from iris360.progress import LOG, phase
from iris360.text.enhancer import SHORTENED, EnhancedPrompt

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from iris360.model.residency import HostTensors
    from iris360.text.enhancer import Enhancer


@dataclass(frozen=True, slots=True)
class Asked:
    """A caption as typed, and what its request says about rewriting it.

    Attributes:
        prompt: The caption as typed.
        photographs: Photographs of the request.
        seed: Seed of the request, and of its rewrite.
        enhance: True to rewrite any caption, False never, None by the enhancer's rules.
        raw: Whether the caption is sent exactly as typed.
    """

    prompt: str
    photographs: int
    seed: int
    enhance: bool | None
    raw: bool


class PromptWriting(MemoryControls):
    """A model's prompt enhancer: the rules of `iris360.text.enhancer`, run where the language model can write.

    Attributes:
        enhancer: The prompt enhancer, or None when the model was loaded without it.
        writes: Whether the text encoder was loaded whole, so that it writes.
        stepped_out: The transformer's host copy, kept once it has stepped out of the card for a rewrite (`_writing`),
            so it steps out again without a copy; None until then.
    """

    enhancer: Enhancer | None = None
    writes: bool = False
    stepped_out: HostTensors | None = None

    def _prompted[T](self, asked: Asked, then: Callable[[EnhancedPrompt], T]) -> tuple[EnhancedPrompt, T]:
        """Rewrite the caption by direction when the enhancer's rules say so, and run `then` on the prompt to send.

        A rewritten caption is handed to `then` while the language model is still where it wrote: on the card, also
        where the text encoder otherwise lives in host memory (`_writing`), so the caption the model receives is
        encoded there rather than on the processor (`then` encodes it).

        Args:
            asked: The caption as typed and what the request says about rewriting it.
            then: What to do with the prompt to send, such as composing and encoding it.

        Returns:
            The prompt to send, and what `then` returned.

        Raises:
            InvalidRequestError: A rewrite is asked for (``enhance=True``) from a model loaded without the enhancer.
        """
        prompt, enhance = asked.prompt, asked.enhance
        enhancer = self.enhancer
        if enhancer is None:
            if enhance:
                msg = "this model was loaded without the prompt enhancer (enhancer=None): load it with one to rewrite"
                raise InvalidRequestError(msg)
            kept = EnhancedPrompt.kept(prompt, "the prompt enhancer is not loaded")
            return kept, then(kept)
        reason = enhancer.skip(prompt, photographs=asked.photographs, enhance=enhance, raw=asked.raw)
        if reason is not None:
            LOG.info("prompt: sent as typed: %s", reason)
            kept = EnhancedPrompt.kept(prompt, reason)
            return kept, then(kept)
        started = time.perf_counter()
        with self._writing() as where:
            with phase(f"prompt enhancer wrote on {where}"):
                result = enhancer.rewrite(prompt, seed=asked.seed, photographs=asked.photographs)
            told(result, time.perf_counter() - started)
            return result, then(result)

    @contextmanager
    def _writing(self) -> Iterator[torch.device]:
        """Run a block with the text encoder's language model where it writes, and say where.

        It writes where it encodes (on the card, or copied there for the block when parked or offloaded), except when
        it lives in host memory beside a transformer on a card: it is then copied to the card for the block (from
        pinned memory, pinned on the first rewrite when the machine allows), and the transformer steps out to host
        memory meanwhile, since the card holds only one of the two.

        Yields:
            The device the language model writes on.
        """
        encoder, home = self.text_encoder, self.denoiser.device
        if encoder.device.type != "cpu" or self.offload is not None or home.type != "cuda":
            with self._resident(encoder):
                yield self.offload or encoder.device
            return
        if not next(encoder.parameters()).is_pinned() and can_pin(tensor_bytes(encoder)):
            pin_tensors(encoder)  # once: later copies to the card are faster, and the memory is the same
        with self._step_out(), self._resident(encoder, home):
            yield home

    @contextmanager
    def _step_out(self) -> Iterator[None]:
        """Run a block with the transformer in host memory, then put it back on its card.

        The first time copies it to host memory (pinned when the machine allows it) and keeps that copy, so later
        blocks only drop the card's copy and copy it back.

        Yields:
            Nothing; the card holds no transformer inside the block.
        """
        denoiser = self.denoiser
        card = denoiser.device
        if self.stepped_out is None:
            denoiser.cpu()
            if can_pin(tensor_bytes(denoiser)):
                pin_tensors(denoiser)
            self.stepped_out = host_tensors(denoiser)
        else:
            restore_tensors(denoiser, self.stepped_out)
        with torch.cuda.device(card):
            torch.cuda.empty_cache()
        try:
            yield
        finally:
            denoiser.to(card, non_blocking=True)


def told(result: EnhancedPrompt, seconds: float) -> None:
    """Log the enhancer's verdict, as a warning when the prompt is sent as typed or shortened, and the rewrite."""
    level = INFO if result.rewritten and SHORTENED not in result.reason else WARNING
    LOG.log(level, "prompt: %s (%.1f s with its moves)", result.reason, seconds)
    if result.rewritten:
        LOG.info("prompt: %s", result.text.replace("\n\n", " "))
