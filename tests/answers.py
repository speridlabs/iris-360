"""Answers a writer may give, and a writer that gives them in order: the fixtures of the prompt enhancer's tests."""

from __future__ import annotations

from typing import Final

FILLER: Final = " ".join(["The stones are grey and the light is soft."] * 2)
VALID: Final = f"""A quiet lake on a clear day, seen from a pier. The observer stands on its planks. {FILLER}

Ahead, a small boat of red wood rests on calm water. {FILLER}

To the right, tall pines rise from the shore.

Behind the observer, the pier runs back to a grassy bank.

To the left, a grey cliff drops into the lake. {FILLER}

Overhead, a pale pink sky holds a few thin clouds.

Underfoot, wet planks of dark timber. Clear daylight falls across the water. {FILLER}"""
"""An answer laid out by direction for "a quiet lake"."""
SIGN: Final = 'a bakery with a shop sign that says "FRESH BREAD"'
"""A prompt that asks for a text."""


class Scripted:
    """A writer that gives its answers in order and remembers what it was asked.

    Args:
        answers: The answers to give, one a call.
    """

    def __init__(self, *answers: str) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.answers = list(answers)
        self.calls: list[tuple[str, str, int]] = []

    def write(self, system: str, request: str, *, seed: int) -> str:
        """Give the next answer."""
        self.calls.append((system, request, seed))
        return self.answers.pop(0)
