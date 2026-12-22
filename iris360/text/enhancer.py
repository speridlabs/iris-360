"""The prompt enhancer: a prompt rewritten by direction, the layout the panorama models read best.

The models read best a prompt that says what the place is, then what is ahead, to the right, behind, to the left,
overhead and underfoot: a prompt gives a better panorama once it is written out that way. The enhancer is one call to
a language model: the system prompt (`iris360.text.instructions.SYSTEM_PROMPT`) explains the task, the request carries
the user's prompt as typed, and the answer is the prompt the model receives. The `Enhancer` decides whether a prompt
is rewritten and asks a `Writer` for the rewrite, once:

- every prompt alone is rewritten by default;
- a prompt with photographs is sent as typed unless the call asks for the rewrite (``enhance=True``): the writer
  cannot see the photographs, and its rewrite describes a place of its own ahead, where the first photograph goes;
- photographs alone are never rewritten: there is no prompt to rewrite;
- ``enhance=False`` turns it off for a call, and a raw prompt (``raw_prompt=True``) is never rewritten;
- `EnhancerConfig.keep_words`, when set, sends a prompt of that many words or more as written unless the call asks
  for the rewrite (``enhance=True``); it is not set by default.

The writer is called once per request, and what it wrote is sent as written: no code reads the prompt before the
call or mends the answer after it, and whatever a rewrite must hold is said in the system prompt. Only an empty
answer sends the prompt as typed.

The writer of the package is the text encoder's own language model (`iris360.text.writer.LocalWriter`): no network,
no key. Any object with the `Writer` method works, a stub in tests or another language model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Protocol

from iris360.errors import InvalidRequestError
from iris360.text.instructions import SYSTEM_PROMPT


@dataclass(frozen=True, slots=True, kw_only=True)
class EnhancerConfig:
    """How the prompt enhancer rewrites.

    Attributes:
        keep_words: When set, a prompt of this many words or more is sent as written unless a call asks for the
            rewrite; None (the default) rewrites every prompt.
        temperature: Sampling temperature of the writer.
        top_p: Nucleus sampling share of the writer.
        top_k: Most candidate tokens of each sampling step.
        max_new_tokens: Most tokens an answer may take; a longer one is cut there.
        system_prompt: The instructions the writer follows.

    Example:
        >>> EnhancerConfig().keep_words is None
        True
    """

    keep_words: int | None = None
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    max_new_tokens: int = 640
    system_prompt: str = SYSTEM_PROMPT

    def __post_init__(self) -> None:
        """Refuse settings that cannot work.

        Raises:
            InvalidRequestError: A bound is not positive, or a sampling setting is out of range.
        """
        keep = 1 if self.keep_words is None else self.keep_words
        if min(keep, self.max_new_tokens) < 1:
            msg = "keep_words (when set) and max_new_tokens are positive"
            raise InvalidRequestError(msg)
        if not (self.temperature > 0 and 0 < self.top_p <= 1 and self.top_k >= 1 and self.system_prompt.strip()):
            msg = "temperature is above 0, top_p in (0, 1], top_k at least 1, and the system prompt not empty"
            raise InvalidRequestError(msg)


DEFAULT_ENHANCER: Final = EnhancerConfig()
"""The enhancer every model loads unless told otherwise."""

PHOTOGRAPHED: Final = "the prompt comes with photographs, which the writer cannot see (enhance=True rewrites it)"
"""Why a prompt with photographs is sent as typed by default. Measured on December 18, 2026 with `fast`, one seed:
rewritten, three prompts with photographs of a room lost that room (the rewrite's own view ahead replaced the first
photograph); sent as typed, the same prompt kept the photographed room ahead and added what it named."""
EMPTY: Final = "the writer gave an empty answer: the prompt is sent as typed"
"""Why a prompt is sent as typed when the writer's answer is empty."""
IN_ENGLISH: Final = "Write the description of this place in English."
"""The last line of every request: the one reminder a writer needs when the prompt is in another language."""
SHORTENED: Final = "shortened"
"""How a reason says that the rewrite has fewer words than the prompt as typed; such a rewrite is logged as a
warning, so that a long prompt is never cut without a word."""


@dataclass(frozen=True, slots=True)
class EnhancedPrompt:
    """The prompt a request sends to the model, and whether the enhancer rewrote it.

    Attributes:
        typed: The prompt as the user gave it.
        text: The prompt sent on: the rewrite, or the typed prompt.
        rewritten: Whether `text` is a rewrite.
        reason: Why the prompt was or was not rewritten.
    """

    typed: str
    text: str
    rewritten: bool
    reason: str

    @classmethod
    def kept(cls, prompt: str, reason: str) -> EnhancedPrompt:
        """The prompt sent as typed, and why."""
        return cls(prompt, prompt, rewritten=False, reason=reason)


class Writer(Protocol):
    """Something that writes text from instructions: a language model."""

    def write(self, system: str, request: str, *, seed: int) -> str:
        """Answer a request following the instructions.

        Args:
            system: The instructions and examples.
            request: The request.
            seed: Seed of the sampling: the same seed gives the same answer.

        Returns:
            The answer.
        """
        ...


class Enhancer:
    """Rewrite prompts by direction with a writer, in one call each, and send what it wrote.

    Args:
        writer: The language model that writes the rewrites.
        config: How to rewrite.

    Example:
        >>> class Echo:
        ...     def write(self, system: str, request: str, *, seed: int) -> str:
        ...         return "A quiet lake on a clear day."
        >>> result = Enhancer(Echo())("a quiet lake", seed=0)
        >>> result.rewritten, result.text, result.reason
        (True, 'A quiet lake on a clear day.', 'rewritten by direction')
    """

    def __init__(self, writer: Writer, config: EnhancerConfig = DEFAULT_ENHANCER) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.writer = writer
        self.config = config

    def __call__(
        self, prompt: str, *, seed: int, photographs: int = 0, enhance: bool | None = None, raw: bool = False
    ) -> EnhancedPrompt:
        """Rewrite a prompt when the rules say so.

        Args:
            prompt: The prompt as typed.
            seed: Seed of the writer's sampling.
            photographs: Photographs of the request.
            enhance: True to rewrite any prompt, False never, None by the rules (the module's description).
            raw: Whether the prompt is sent exactly as typed (``raw_prompt``); it is then never rewritten.

        Returns:
            The prompt to send on.
        """
        reason = self.skip(prompt, photographs=photographs, enhance=enhance, raw=raw)
        if reason is not None:
            return EnhancedPrompt.kept(prompt, reason)
        return self.rewrite(prompt, seed=seed, photographs=photographs)

    def skip(self, prompt: str, *, photographs: int = 0, enhance: bool | None = None, raw: bool = False) -> str | None:
        """Say why a prompt is sent as typed, or None when it is to be rewritten.

        The rules are read in order; the first that applies gives the reason.

        Args:
            prompt: The prompt as typed.
            photographs: Photographs of the request.
            enhance: True to rewrite any prompt, False never, None by the rules.
            raw: Whether the prompt is sent exactly as typed.

        Returns:
            The reason, or None.
        """
        words, keep = len(prompt.split()), self.config.keep_words
        rules = (
            (not words, "no prompt to rewrite"),
            (enhance is False, "the prompt enhancer is off for this request"),
            (raw, "a raw prompt is sent exactly as typed"),
            (enhance is None and photographs > 0, PHOTOGRAPHED),
            (
                enhance is None and keep is not None and words >= keep,
                f"a prompt of {words} words is the user's own description (from {keep} words)",
            ),
        )
        return next((reason for applies, reason in rules if applies), None)

    def rewrite(self, prompt: str, *, seed: int, photographs: int = 0) -> EnhancedPrompt:
        """Ask the writer for a rewrite, once, and send what it wrote; an empty answer sends the prompt as typed.

        Args:
            prompt: The prompt as typed.
            seed: Seed of the writer's sampling.
            photographs: Photographs of the request.

        Returns:
            The rewrite, whose reason says when it has fewer words than the prompt as typed.
        """
        answer = self.writer.write(self.config.system_prompt, self.request(prompt, photographs), seed=seed).strip()
        if not answer:
            return EnhancedPrompt.kept(prompt, EMPTY)
        typed, written = len(prompt.split()), len(answer.split())
        shorter = f"; {SHORTENED} from {typed} words to {written}" if written < typed else ""
        return EnhancedPrompt(prompt, answer, rewritten=True, reason=f"rewritten by direction{shorter}")

    @staticmethod
    def request(prompt: str, photographs: int) -> str:
        """Frame a prompt as the request the system prompt answers: the prompt as typed, then the language to write in.

        The last line reminds the writer to answer in English, which a prompt in another language needs.

        Args:
            prompt: The prompt as typed.
            photographs: Photographs of the request.

        Returns:
            The request.
        """
        photos = f"\nIt comes with {photographs} photographs of the place." if photographs else ""
        return f"Request: {' '.join(prompt.split())}{photos}\n\n{IN_ENGLISH}"
