"""Memory and speed controls shared by every model: tiling, parking, offload, compilation."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Self, override

import torch

from iris360.component import FixedPrecision
from iris360.errors import InvalidRequestError
from iris360.model.memory import GIB
from iris360.model.residency import PIN_HEADROOM, can_pin, host_tensors, pin_tensors, restore_tensors, tensor_bytes
from iris360.precision import UNDECIDED, refuse_compile
from iris360.progress import LOG

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch import nn

    from iris360.diffusion.denoiser import Denoiser
    from iris360.model.memory import MemoryPlan, Residence
    from iris360.precision import Choice
    from iris360.text.encoder import TextEncoder
    from iris360.vae.decoder import Decoder
    from iris360.weights import Stored


class MemoryControls(FixedPrecision):
    """Where a model's components live, and which weights it read.

    Attributes:
        denoiser: The transformer and its schedule.
        text_encoder: The cut text encoder.
        decoder: The seamless VAE decoder.
        offload: The card components are copied to for each request, or None when nothing is offloaded.
        precision: The weights read, and why (`iris360.precision.Choice`).
        shared: Whether the text encoder and autoencoder are shared with another model; they then stay where they
            are.
        memory: The placement ``device="auto"`` chose, which refuses requests the card cannot hold; the controls
            below re-price it when they move the model. None when the devices were set by hand.
        stored: The precision of the loaded weights: ``"bf16"``, or ``"int8"`` for 8-bit weights.
    """

    denoiser: Denoiser
    text_encoder: TextEncoder
    decoder: Decoder
    offload: torch.device | None = None
    precision: Choice = UNDECIDED
    shared: bool = False
    memory: MemoryPlan | None = None
    stored: Stored = "bf16"

    @override
    def compile(self, *args: object, **kwargs: object) -> None:
        """Compile the transformer's repeated blocks with ``torch.compile`` (full graph).

        For the full-precision weights (``precision="bf16"``): the first request of each shape then pays 10-30 s of
        compilation; the kernels are cached on disk for the next process. Compiled and eager outputs of one seed
        differ by rounding (0.1-0.3 levels of 255 on average).

        Args:
            *args: Positional arguments of ``torch.compile``.
            **kwargs: Keyword arguments of ``torch.compile``.

        Raises:
            InvalidRequestError: The model holds the 8-bit weights, whose compilation does not finish.
        """
        refuse_compile(self.stored)
        self.denoiser.compile(*args, **kwargs)

    def enable_vae_tiling(self) -> Self:
        """Decode in overlapping tiles: 4.0 GiB of the card instead of 27.4 GiB at 3200 x 1600.

        Tiles are normalized one by one, which can leave a soft band on a smooth sky; the whole decode is preferred
        wherever it fits.

        Returns:
            The model.
        """
        self._moved(tiled=True)
        self.decoder.tiled = True
        return self

    def disable_vae_tiling(self) -> Self:
        """Decode the panorama whole (the default).

        Returns:
            The model.
        """
        self._moved(tiled=False)
        self.decoder.tiled = False
        return self

    def park_text_encoder(self, device: str | torch.device = "cuda") -> Self:
        """Keep the text encoder in pinned host memory and copy it to the card only while it encodes.

        Saves the encoder's 10.9 GiB on the card for 0.5-3 s per request with a new prompt.

        Args:
            device: The card the transformer is on.

        Returns:
            The model.

        Raises:
            InvalidRequestError: The device is not a CUDA card, the transformer is not on it, or the text encoder is
                shared with another model.
        """
        self._refuse_shared()
        target, home = torch.device(device), self.denoiser.device
        if target.type != "cuda":
            msg = "parking the text encoder needs a CUDA card"
            raise InvalidRequestError(msg)
        if home.type != "cuda" or target.index not in (None, home.index):
            msg = f"the transformer is on {home}, not on {target}"
            raise InvalidRequestError(msg)
        self._moved("parked")
        self.text_encoder.cpu()
        pin_tensors(self.text_encoder)
        self.offload = home
        LOG.info("text encoder: parked in pinned host memory, copied to %s for each new prompt", home)
        return self

    def enable_model_cpu_offload(self, device: str | torch.device = "cuda", *, pin_memory: bool | None = None) -> Self:
        """Keep every component in host memory and copy one at a time to the card while it runs.

        A capacity option, not a speed option: the transformer (16.9 GiB) is copied for each request.

        Args:
            device: The card components are copied to.
            pin_memory: Pin the host copies, for faster copies; pinned memory cannot be paged, so the process then
                needs about 41 GiB of host memory. None pins when the machine (or its container) allows that much.

        Returns:
            The model.

        Raises:
            InvalidRequestError: The device is not a CUDA card, the text encoder and autoencoder are shared with
                another model, or ``pin_memory=True`` on a machine without the memory.
        """
        self._refuse_shared()
        target = torch.device(device)
        if target.type != "cuda" or not torch.cuda.is_available():
            msg = "model offload needs a CUDA card"
            raise InvalidRequestError(msg)
        weights = tensor_bytes(self)
        fits = can_pin(weights)
        if pin_memory and not fits:
            msg = (
                f"pinning needs about {(weights + PIN_HEADROOM) / GIB:.0f} GiB of host memory, more than this "
                "machine allows: pass pin_memory=False"
            )
            raise InvalidRequestError(msg)
        pin = fits if pin_memory is None else pin_memory
        self._moved("offload")
        self.cpu()
        if pin:
            pin_tensors(self)
        self.offload = target
        LOG.info(
            "offload: %.1f GiB in %s host memory, copied to %s one component at a time",
            weights / GIB,
            "pinned" if pin else "pageable",
            target,
        )
        return self

    def disable_model_cpu_offload(self) -> Self:
        """Stop copying components for each request; they stay where they are now.

        Returns:
            The model.
        """
        self.memory = None
        self.offload = None
        return self

    def _moved(self, residence: Residence | None = None, *, tiled: bool | None = None) -> None:
        """Re-price the automatic plan for a placement a control moved the model to."""
        if self.memory is not None:
            self.memory = self.memory.moved(residence, tiled=tiled)

    def _refuse_shared(self) -> None:
        """Refuse to move parts another model also uses."""
        if self.shared:
            msg = "this model shares its text encoder and autoencoder with another one: load it alone to move them"
            raise InvalidRequestError(msg)

    def _serve(self, choice: Choice) -> Choice:
        """Keep the resolved precision as the model's record and log why it was chosen.

        Args:
            choice: The weights read, and why.

        Returns:
            The model's precision record.
        """
        LOG.log(choice.level, "precision: %s", choice.reason)
        self.precision = choice
        return choice

    @contextmanager
    def _resident(self, component: nn.Module, target: torch.device | None = None) -> Iterator[None]:
        """Run a block with `component` on a card (the offload card by default), then return it to host memory.

        Without offload and without `target` the component stays where it is.

        Args:
            component: The component the block uses.
            target: The card to run it on; None is the offload card.

        Yields:
            Nothing; the component is on the card inside the block.
        """
        target = target or self.offload
        origin = next(component.parameters()).device
        if target is None or origin == target:
            yield
            return
        kept = host_tensors(component) if origin.type == "cpu" else None
        try:
            component.to(target, non_blocking=True)
            yield
        finally:
            if kept is not None:
                restore_tensors(component, kept)
            else:
                component.to(origin)
            with torch.cuda.device(target):
                torch.cuda.empty_cache()
