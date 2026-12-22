"""The text a request sends to the encoder: the caption wrapped in the template the models expect."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from iris360.errors import InvalidRequestError, PanoramaWarning

if TYPE_CHECKING:
    from collections.abc import Callable

WRAPPERS: Final = (
    "A 360-degree panorama of ",
    "A high-quality 360-degree panorama of ",
    "A complete equirectangular 360 scene: ",
    "A panoramic 360-degree environment of ",
    "A seamless 360-degree equirectangular panorama of ",
)
"""Openings a user may type before the caption; the caption is taken after them so that it is not wrapped twice."""

PARAGRAPH_BREAK: Final = re.compile(r"[ \t]*\n[ \t]*\n\s*")
SENTENCE_END: Final = re.compile("[.!?][\"'\u201d\u2019)\\]]*$")


@dataclass(frozen=True, slots=True)
class Prompt:
    """The exact text a request sends to the encoder.

    Attributes:
        text: The text, template included.
        trimmed: Words dropped from the end of the caption so that the text fits the encoder.
    """

    text: str
    trimmed: int = 0

    @property
    def notes(self) -> tuple[str, ...]:
        """A note for the panorama when words were dropped."""
        if not self.trimmed:
            return ()
        return (f"the prompt was shortened by {self.trimmed} words at its end to fit the text encoder",)


def compose(  # noqa: PLR0913  keyword-only parts of a prompt, each with a default
    prompt: str,
    *,
    template: str,
    reference_only: str,
    references: bool,
    raw: bool,
    sentence: str,
    count: Callable[[str], int],
    limit: int,
) -> Prompt:
    """Build the text of a request from the user's caption.

    The caption is wrapped in `template`; `sentence` (the no-people sentence) is placed at the end of the caption's
    first paragraph unless the caption already says it. A request with photographs and no caption sends
    `reference_only` (plus the sentence). A caption too long for the encoder loses words from its end.

    Args:
        prompt: The user's caption.
        template: Template with a ``{prompt}`` field.
        reference_only: Text of a request with photographs and no caption.
        references: Whether the request gives photographs.
        raw: Send the caption exactly as typed: no template, no sentence.
        sentence: Sentence placed in the caption, or an empty string.
        count: Counts the encoder tokens of a text.
        limit: Tokens the encoder reads.

    Returns:
        The text and how many words were dropped.
    """
    if references and not prompt.strip():
        return Prompt(" ".join(filter(None, (reference_only, sentence))))
    stated = bool(sentence) and sentence.rstrip(".") in " ".join(prompt.split())
    if raw or not prompt.strip() or stated or _rendered(prompt, template, reference_only):
        sentence = ""

    def wrap(caption: str) -> str:
        placed = place_in_caption(caption, sentence)
        if references and not placed.strip():
            return reference_only
        return apply_template(placed, template, reference_only, raw=raw)

    return fit(prompt, wrap, count, limit)


def fit(text: str, wrap: Callable[[str], str], count: Callable[[str], int], limit: int) -> Prompt:
    """Drop the fewest words from the end of `text` so that `wrap(text)` fits `limit` tokens.

    Args:
        text: The caption.
        wrap: Turns a caption into the full text.
        count: Counts the tokens of a full text.
        limit: Tokens the encoder reads.

    Returns:
        The full text and how many words were dropped.

    Raises:
        InvalidRequestError: Not even one word fits.
    """
    whole = wrap(text)
    if count(whole) <= limit:
        return Prompt(whole)
    ends = [word.end() for word in re.finditer(r"\S+", text)]
    low, high = 0, len(ends) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if count(wrap(text[: ends[middle - 1]].strip())) <= limit:
            low = middle
        else:
            high = middle - 1
    if low == 0:
        msg = "the prompt does not fit the text encoder even with one word"
        raise InvalidRequestError(msg)
    dropped = len(ends) - low
    warnings.warn(
        f"the prompt holds {len(ends)} words and the text encoder reads {limit} tokens: its last {dropped} "
        "words were dropped",
        PanoramaWarning,
        stacklevel=4,
    )
    return Prompt(wrap(text[: ends[low - 1]].strip()), dropped)


def place_in_caption(caption: str, sentence: str) -> str:
    """Place `sentence` at the end of the caption's first paragraph."""
    if not sentence or not caption.strip():
        return caption
    first, *rest = PARAGRAPH_BREAK.split(caption.strip(), maxsplit=1)
    placed = f"{first if SENTENCE_END.search(first) else first + '.'} {sentence}"
    return f"{placed}\n\n{rest[0]}" if rest else placed


def apply_template(prompt: str, template: str, reference_only: str, *, raw: bool) -> str:
    """Wrap a caption in the template, unless it is raw or already wrapped.

    Args:
        prompt: The caption.
        template: Template with a ``{prompt}`` field.
        reference_only: Text sent when the caption is empty.
        raw: Return the caption with its whitespace normalized and nothing else.

    Returns:
        The full text.

    Raises:
        InvalidRequestError: The caption nests one template inside another.
    """
    normalized = " ".join(prompt.split())
    if raw or normalized == reference_only:
        return normalized
    if not normalized.rstrip(".!?").strip():
        return reference_only
    prefix, suffix = template.split("{prompt}")
    if normalized.startswith(prefix) and normalized.endswith(suffix):
        if prefix in normalized[len(prefix) :]:
            msg = "the prompt nests the panorama template inside itself"
            raise InvalidRequestError(msg)
        return normalized
    typed = next((wrapper for wrapper in WRAPPERS if f"{normalized} ".startswith(wrapper)), "")
    caption = normalized[len(typed) :].rstrip(".!?").rstrip()
    return prefix + caption + suffix if caption else reference_only


def _rendered(prompt: str, template: str, reference_only: str) -> bool:
    normalized = " ".join(prompt.split())
    prefix, suffix = template.split("{prompt}")
    return normalized == reference_only or (normalized.startswith(prefix) and normalized.endswith(suffix))
