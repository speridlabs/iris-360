"""The denoiser: Euler flow matching with the transformer over the weights' schedule."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, override

import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu
from diffusers.utils.torch_utils import randn_tensor

from iris360.component import Component
from iris360.diffusion.conditioning import Conditioning, Latents
from iris360.diffusion.guidance import FlowPredictor, joint_calls
from iris360.diffusion.schedule import Schedule
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.progress import Steps
from iris360.recipe import MAX_STEPS
from iris360.utils.latents import CHANNELS, grid, latent_ids, pack

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


MIN_WIDTH: Final = 1024
MAX_WIDTH: Final = 8192
WIDTH_STEP: Final = 32


class Denoiser(Component[Conditioning, Latents]):
    """Integrate a request's noise into panorama tokens; the transformer is the only weight holder.

    Args:
        transformer: The variant folder holding the transformer.
        scheduler: The base model's ``scheduler`` folder.
        device: Device the transformer is loaded onto.
        text_width: Width of the text encoder's stacked hidden states, checked against the transformer's.

    Raises:
        IncompatibleWeightsError: The transformer does not match this text encoder.
    """

    def __init__(self, transformer: Path, scheduler: Path, *, device: torch.device, text_width: int) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        if self.blank(Flux2Transformer2DModel, transformer).config["joint_attention_dim"] != text_width:
            msg = "this transformer does not match this text encoder's hidden states"
            raise IncompatibleWeightsError(msg)
        self.transformer = self.load(Flux2Transformer2DModel, transformer, dtype=torch.bfloat16, device=device)
        self.schedule = Schedule(scheduler)
        self.compiled = False

    @override
    def forward(
        self,
        x: Conditioning,
        *,
        seed: int = 0,
        width: int = 3200,
        steps: int = 50,
        mu: float | None = None,
        nodes: Sequence[int] = (),
    ) -> Latents:
        """Denoise one request.

        The noise of a seed is drawn by a generator on the transformer's device, as diffusers' pipeline draws it:
        the same seed gives the same panorama on the same card model and software, and another panorama on another
        card model.

        Args:
            x: The request's conditioning, on this module's device.
            seed: Seed of the starting noise.
            width: Output width.
            steps: Steps of the schedule.
            mu: Flow shift; None uses diffusers' empirical shift for the number of tokens.
            nodes: For a few-step model, the schedule steps it is called at.

        Returns:
            The denoised target tokens.
        """
        self.check(width, steps)
        device = self.device
        rows, columns = grid(width)
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = randn_tensor((1, CHANNELS, rows, columns), generator=[generator], device=device, dtype=torch.bfloat16)
        latents, ids = pack(noise), latent_ids(rows, columns).to(device)
        if mu is None:
            mu = compute_empirical_mu(latents.shape[1], steps)
        scheduler = self.schedule.scheduler(steps, mu, device, nodes=nodes)
        predict = FlowPredictor(self.transformer, x)
        progress = Steps(len(scheduler.timesteps))
        for timestep in scheduler.timesteps:
            latents = scheduler.step(predict(latents, ids, timestep), timestep, latents, return_dict=False)[0]
            progress.advance()
        return Latents(latents, width)

    def joint_calls(self, floor: float | None, *, steps: int, width: int, mu: float | None) -> int:
        """Count the steps of a request that run joint guidance (three forwards instead of two).

        Args:
            floor: The sigma floor, or None.
            steps: Steps of the schedule.
            width: Output width.
            mu: Flow shift, or None for the empirical one.

        Returns:
            Steps at or above the floor.
        """
        self.check(width, steps)
        rows, columns = grid(width)
        if mu is None:
            mu = compute_empirical_mu(rows * columns, steps)
        timesteps = self.schedule.scheduler(steps, mu, torch.device("cpu")).timesteps
        return joint_calls(tuple(float(timestep) for timestep in timesteps), floor)

    @override
    def compile(self, *args: object, **kwargs: object) -> None:
        """Compile the repeated transformer blocks (regional ``torch.compile``, full graph); a second call does nothing.

        Args:
            *args: Positional arguments of ``torch.compile``.
            **kwargs: Keyword arguments of ``torch.compile``; ``fullgraph`` defaults to True.
        """
        if self.compiled:
            return
        self.transformer.compile_repeated_blocks(*args, **{"fullgraph": True, **kwargs})
        self.compiled = True

    @staticmethod
    def check(width: int, steps: int) -> None:
        """Refuse a width or a number of steps outside what the sampler can take.

        Args:
            width: Output width: an integer multiple of 32 in [1024, 8192].
            steps: Steps: an integer in [1, 200].

        Raises:
            InvalidRequestError: Either is out of range.
        """
        if not _whole(width) or width % WIDTH_STEP or not MIN_WIDTH <= width <= MAX_WIDTH:
            msg = f"width is an integer multiple of {WIDTH_STEP} in [{MIN_WIDTH}, {MAX_WIDTH}], got {width!r}"
            raise InvalidRequestError(msg)
        if not _whole(steps) or not 1 <= steps <= MAX_STEPS:
            msg = f"steps is an integer in [1, {MAX_STEPS}], got {steps!r}"
            raise InvalidRequestError(msg)


def _whole(value: object) -> bool:
    # Callers outside typed code pass floats or booleans; neither is a width or a number of steps.
    return isinstance(value, int) and not isinstance(value, bool)
