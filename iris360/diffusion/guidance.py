"""Guided velocity prediction.

The order of the operations below is the reference sampler's. In bfloat16, ``a + s * (b - a)`` and the same sum
written another way are different numbers, and the difference compounds over 50 steps, so the expressions are kept
as they are and covered by bit-parity tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    from iris360.diffusion.conditioning import Conditioning, JointGuidance, ReferenceTokens, TextTokens

type Arguments = dict[str, torch.Tensor | None]


class FlowPredictor:
    """Predict the guided velocity of one step for one request.

    Args:
        transformer: The transformer.
        conditioning: The request's conditioning, on the transformer's device.
    """

    def __init__(self, transformer: Flux2Transformer2DModel, conditioning: Conditioning) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.transformer = transformer
        self.conditioning = conditioning

    def __call__(self, latents: torch.Tensor, latent_ids: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Predict the velocity of the target tokens at one timestep.

        Args:
            latents: (1, T, 128) noisy target tokens.
            latent_ids: (1, T, 4) their position ids.
            timestep: The scheduler's timestep (0-1000).

        Returns:
            (1, T, 128) guided velocity of the target tokens.
        """
        c, length = self.conditioning, latents.shape[1]
        arguments = self.arguments(latents, latent_ids, timestep, references=c.references)
        if c.joint is None:
            return self.text(arguments, length)
        if not self.joint_at(arguments, c.joint):
            return self.negative_term(arguments, c.joint, length)
        bare = self.arguments(latents, latent_ids, timestep, references=None)
        return self.joint(arguments, bare, c.joint, length)

    def text(self, arguments: Arguments, length: int) -> torch.Tensor:
        """Text guidance: ``v(N) + cfg * (v(c) - v(N))``, or ``v(c)`` alone when there is nothing to guide away from."""
        c = self.conditioning
        if c.negative is None or c.cfg == 1:
            return self.flow(arguments, c.text)[:, :length]
        conditional = self.flow(arguments, c.text)
        unconditional = self.flow(arguments, c.negative)
        return (unconditional + c.cfg * (conditional - unconditional))[:, :length]

    def negative_term(self, arguments: Arguments, joint: JointGuidance, length: int) -> torch.Tensor:
        """Below the sigma floor: ``v(c, I) + negative_scale * (v(c, I) - v(N, I))``."""
        c = self.conditioning
        both = self.flow(arguments, c.text)[:, :length]
        if c.negative is None:
            return both
        return both + joint.negative_scale * (both - self.flow(arguments, c.negative)[:, :length])

    def joint(self, arguments: Arguments, bare: Arguments, joint: JointGuidance, length: int) -> torch.Tensor:
        """At or above the floor: ``v(0, 0) + scale * (v(c, I) - v(0, 0)) + negative_scale * (v(c, I) - v(N, I))``."""
        c = self.conditioning
        unconditional = None if joint.scale == 1 else self.flow(bare, joint.empty)
        both = self.flow(arguments, c.text)[:, :length]
        guided = both if unconditional is None else unconditional + joint.scale * (both - unconditional)
        if c.negative is None:
            return guided
        return guided + joint.negative_scale * (both - self.flow(arguments, c.negative)[:, :length])

    @staticmethod
    def joint_at(arguments: Arguments, joint: JointGuidance) -> bool:
        """Whether joint guidance runs at this step: always without a floor, else while sigma >= floor."""
        timestep = arguments["timestep"]
        return joint.floor is None or (timestep is not None and float(timestep.reshape(-1)[0]) >= joint.floor)

    def arguments(
        self,
        latents: torch.Tensor,
        latent_ids: torch.Tensor,
        timestep: torch.Tensor,
        *,
        references: ReferenceTokens | None,
    ) -> Arguments:
        """Build the transformer's keyword arguments, with the photograph tokens appended after the target's."""
        hidden = latents if references is None else torch.cat((latents, references.tokens), dim=1)
        ids = latent_ids if references is None else torch.cat((latent_ids, references.ids), dim=1)
        return {
            "hidden_states": hidden.to(self.transformer.dtype),
            "img_ids": ids,
            "timestep": transformer_timestep(timestep, latents.shape[0], latents.dtype),
            "guidance": None,
        }

    def flow(self, arguments: Arguments, text: TextTokens) -> torch.Tensor:
        """Run one transformer forward with the given text."""
        output: torch.Tensor = self.transformer(
            **arguments,
            encoder_hidden_states=text.embeds,
            txt_ids=text.ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        return output


def transformer_timestep(timestep: torch.Tensor, batch: int, dtype: torch.dtype) -> torch.Tensor:
    """Turn a scheduler timestep (0-1000) into the transformer's sigma input, in the latents' dtype."""
    return timestep.expand(batch).to(dtype) / 1000


def joint_calls(timesteps: Sequence[float], floor: float | None, dtype: torch.dtype = torch.bfloat16) -> int:
    """Count the steps of a schedule that run joint guidance.

    Args:
        timesteps: The schedule's timesteps (0-1000).
        floor: The sigma floor, or None for every step.
        dtype: Dtype the sigma is compared in (the latents' dtype).

    Returns:
        The number of steps at or above the floor.
    """
    if floor is None:
        return len(timesteps)
    sigmas = (transformer_timestep(torch.tensor(t, dtype=torch.float32), 1, dtype) for t in timesteps)
    return sum(float(sigma.reshape(-1)[0]) >= floor for sigma in sigmas)
