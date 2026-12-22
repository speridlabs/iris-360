"""The flow-matching Euler schedule of the weights, built fresh for every request."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

import numpy as np
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

from iris360.errors import IncompatibleWeightsError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch

WHOLE_ONLY: Final = (
    "use_flow_sigmas",
    "shift_terminal",
    "use_karras_sigmas",
    "use_exponential_sigmas",
    "use_beta_sigmas",
    "invert_sigmas",
)
"""Scheduler options under which a subset of steps would not be the whole schedule's steps."""


class Scheduler(Protocol):
    """The part of diffusers' FlowMatchEulerDiscreteScheduler the sampling loop uses."""

    sigmas: torch.Tensor
    timesteps: torch.Tensor

    def step(
        self,
        prediction: torch.Tensor,
        timestep: torch.Tensor,
        latents: torch.Tensor,
        *,
        return_dict: Literal[False],
    ) -> tuple[torch.Tensor]:
        """Advance the latents by one Euler step."""
        ...


class Schedule:
    """The weights' scheduler configuration.

    Args:
        folder: The base model's ``scheduler`` folder.
    """

    def __init__(self, folder: Path) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.config: dict[str, object] = json.loads((folder / "scheduler_config.json").read_text())

    def scheduler(self, steps: int, mu: float, device: torch.device, *, nodes: Sequence[int] = ()) -> Scheduler:
        """Build a scheduler for one request.

        Args:
            steps: Steps of the schedule.
            mu: Flow shift.
            device: Device of the timesteps.
            nodes: For a few-step model, the indices of the schedule's steps it is called at; empty for every step.

        Returns:
            A scheduler positioned at its first step.

        Raises:
            IncompatibleWeightsError: The configuration does not allow calling a subset of the schedule.
        """
        if nodes and any(self.config.get(name) for name in WHOLE_ONLY):
            msg = f"this scheduler sets one of {WHOLE_ONLY}: its calls at nodes would not be its whole schedule's"
            raise IncompatibleWeightsError(msg)
        built = FlowMatchEulerDiscreteScheduler.from_config(dict(self.config))
        scheduler = cast("FlowMatchEulerDiscreteScheduler", built)
        # A few-step model takes the full schedule's grid of sigmas at its nodes; each sigma is then shifted by mu.
        grid = np.linspace(1.0, 1 / steps, steps)
        if nodes:
            grid = grid[list(nodes)]
        sigmas = None if self.config.get("use_flow_sigmas") else grid.tolist()
        scheduler.set_timesteps(num_inference_steps=len(grid), device=device, sigmas=sigmas, mu=mu)
        scheduler.set_begin_index(0)
        return cast("Scheduler", scheduler)
