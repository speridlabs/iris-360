"""The guidance formulas, on a transformer whose velocity is a known function of its inputs."""

from __future__ import annotations

from typing import override

import torch

from iris360.diffusion.conditioning import Conditioning, JointGuidance, ReferenceTokens, TextTokens
from iris360.diffusion.guidance import FlowPredictor, joint_calls

LENGTH = 6


def text(value: float) -> TextTokens:
    """Return text tokens whose first value marks which text they are."""
    return TextTokens(torch.full((1, 4, 3), value), torch.zeros(1, 4, 4))


class Linear(torch.nn.Module):
    """v = text value + 10 * (number of photograph tokens); records every call."""

    dtype = torch.float32

    def __init__(self) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        self.calls = 0

    @override
    def forward(
        self, *, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, **_: object
    ) -> tuple[torch.Tensor]:
        """Return a prediction that tells which text and how many photographs it saw."""
        self.calls += 1
        photographs = hidden_states.shape[1] - LENGTH
        value = float(encoder_hidden_states[0, 0, 0]) + 10 * photographs
        return (torch.full((1, hidden_states.shape[1], 2), value),)


C, N, EMPTY = text(1.0), text(-1.0), text(0.0)
PHOTOS = ReferenceTokens(torch.zeros(1, 2, 2), torch.zeros(1, 2, 4), ((32, 32),))
LATENTS, IDS = torch.zeros(1, LENGTH, 2), torch.zeros(1, LENGTH, 4)


def predict(conditioning: Conditioning, sigma: float) -> tuple[float, int]:
    """Return the guided prediction's first value and the transformer calls it took."""
    transformer = Linear()
    velocity = FlowPredictor(transformer, conditioning)(LATENTS, IDS, torch.tensor(sigma * 1000))  # type: ignore[arg-type]
    assert velocity.shape == (1, LENGTH, 2)
    return float(velocity[0, 0, 0]), transformer.calls


def test_text_guidance_and_a_single_forward() -> None:
    """Text guidance and a single forward."""
    assert predict(Conditioning(C, N, None, 3.5), 0.5) == (-1 + 3.5 * (1 - -1), 2)
    assert predict(Conditioning(C, None, None, 1.0), 0.5) == (1.0, 1)


def test_joint_guidance_above_the_floor_and_the_negative_term_below_it() -> None:
    """Joint guidance above the floor and the negative term below it."""
    joint = JointGuidance(EMPTY, 6.0, 2.5, 0.95)
    conditioning = Conditioning(C, N, PHOTOS, 1.0, joint)
    both, negative, bare = 1 + 20, -1 + 20, 0.0
    assert predict(conditioning, 0.99) == (bare + 6.0 * (both - bare) + 2.5 * (both - negative), 3)
    assert predict(conditioning, 0.5) == (both + 2.5 * (both - negative), 2)
    without = Conditioning(C, None, PHOTOS, 1.0, joint)
    assert predict(without, 0.5) == (both, 1)


def test_joint_calls_count_the_steps_at_or_above_the_floor() -> None:
    """Joint calls count the steps at or above the floor."""
    assert joint_calls([1000.0, 960.0, 950.0, 940.0], 0.95) == 3
    assert joint_calls([1000.0, 500.0], None) == 2
