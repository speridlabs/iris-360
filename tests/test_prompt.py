"""Prompts are placed in the trained template and fit the text encoder's length."""

from __future__ import annotations

import pytest

from iris360.errors import InvalidRequestError, PanoramaWarning
from iris360.recipe import NO_PEOPLE, REFERENCE_ONLY, TEMPLATE
from iris360.text.prompt import apply_template, compose, place_in_caption


def words(text: str) -> int:
    """Return the number of words of a text."""
    return len(text.split())


def composed(
    prompt: str, *, references: bool = False, raw: bool = False, sentence: str = NO_PEOPLE, limit: int = 10_000
) -> str:
    """Compose a prompt with the defaults the tests vary one at a time."""
    return compose(
        prompt,
        template=TEMPLATE,
        reference_only=REFERENCE_ONLY,
        references=references,
        raw=raw,
        sentence=sentence,
        count=words,
        limit=limit,
    ).text


def test_a_caption_is_wrapped_with_the_no_people_sentence_in_its_first_paragraph() -> None:
    """A caption is wrapped with the no people sentence in its first paragraph."""
    text = composed("a quiet alpine lake at dawn\n\nAhead, a wooden pier.")
    assert text.startswith("A seamless 360-degree equirectangular panorama of a quiet alpine lake at dawn. No people")
    assert text.endswith(
        "Ahead, a wooden pier, with continuous left-right wrap, a stable horizon, natural lighting, "
        "and detailed textures."
    )


def test_photographs_alone_send_the_reference_only_text() -> None:
    """Photographs alone send the reference only text."""
    assert composed("", references=True) == f"{REFERENCE_ONLY} {NO_PEOPLE}"
    assert composed("", references=True, sentence="") == REFERENCE_ONLY


def test_a_raw_or_already_wrapped_caption_is_not_wrapped_again() -> None:
    """A raw or already wrapped caption is not wrapped again."""
    assert composed("  exactly   this ", raw=True) == "exactly this"
    wrapped = TEMPLATE.format(prompt="a desert canyon")
    assert composed(wrapped) == wrapped
    expected = TEMPLATE.format(prompt=f"a desert canyon. {NO_PEOPLE[:-1]}")
    assert composed("A 360-degree panorama of a desert canyon.") == expected
    with pytest.raises(InvalidRequestError, match="nests"):
        apply_template(TEMPLATE.format(prompt=TEMPLATE.format(prompt="x")), TEMPLATE, REFERENCE_ONLY, raw=False)


def test_a_caption_that_states_the_sentence_does_not_get_it_twice() -> None:
    """A caption that states the sentence does not get it twice."""
    text = composed(f"an empty chapel. {NO_PEOPLE}")
    assert text.count("No people") == 1
    assert place_in_caption("a hall", NO_PEOPLE) == f"a hall. {NO_PEOPLE}"


def test_a_long_caption_loses_words_from_its_end_with_a_warning() -> None:
    """A long caption loses words from its end with a warning."""
    long = " ".join(f"word{index}" for index in range(100))
    with pytest.warns(PanoramaWarning, match="were dropped"):
        result = compose(
            long,
            template=TEMPLATE,
            reference_only=REFERENCE_ONLY,
            references=False,
            raw=False,
            sentence="",
            count=words,
            limit=60,
        )
    assert words(result.text) <= 60
    assert result.trimmed > 0
    assert "word0" in result.text
    assert "word99" not in result.text
    assert result.notes == (f"the prompt was shortened by {result.trimmed} words at its end to fit the text encoder",)
