"""The reference encoder: photographs into tokens the transformer reads beside the panorama's."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import torch

from iris360.component import Component
from iris360.diffusion.conditioning import ReferenceTokens
from iris360.errors import InvalidRequestError
from iris360.reference import Reference, ReferenceLike
from iris360.utils.cache import Cache
from iris360.utils.latents import pack, reference_ids

if TYPE_CHECKING:
    from iris360.vae.autoencoder import Autoencoder


class ReferenceEncoder(Component[Sequence[ReferenceLike], ReferenceTokens | None]):
    """Conform photographs to supported shapes and encode them with the VAE; repeated sets come from a cache.

    The first photograph is the anchor: the model places it straight ahead, at the centre of the panorama, unless the
    caption names directions ("Ahead, ...", "To the left, ..."): then the caption sets the heading and every
    photograph goes where its content fits.

    Args:
        autoencoder: The shared VAE.
        limit: Largest number of photographs in a request.
        shapes: Supported (width, height) photograph shapes.
    """

    def __init__(self, autoencoder: Autoencoder, *, limit: int, shapes: Sequence[tuple[int, int]]) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        self.autoencoder = autoencoder
        self.limit = limit
        self.shapes = tuple(shapes)
        self.cache = Cache()

    @override
    def forward(self, x: Sequence[ReferenceLike]) -> ReferenceTokens | None:
        """Encode the photographs of a request, in order.

        Args:
            x: The photographs; empty for a text request.

        Returns:
            Their tokens, or None when there is no photograph.

        Raises:
            InvalidRequestError: More photographs than the model takes.
        """
        if not x:
            return None
        if len(x) > self.limit:
            msg = f"this model takes at most {self.limit} photographs, got {len(x)}"
            raise InvalidRequestError(msg)
        references = [Reference.conformed(value, self.shapes) for value in x]
        notes = tuple(f"photograph {index}: {item.note}" for index, item in enumerate(references, start=1) if item.note)
        shapes, digests = tuple(item.shape for item in references), tuple(item.digest for item in references)
        key = hashlib.sha256(json.dumps((digests, shapes)).encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            return ReferenceTokens(cached[0], cached[1], shapes, notes)
        latents = [self.autoencoder(item.pixels) for item in references]
        tokens = torch.cat([pack(latent)[0] for latent in latents])[None].to(torch.bfloat16)
        ids = reference_ids([(latent.shape[-2], latent.shape[-1]) for latent in latents]).to(self.device)
        self.cache.put(key, (tokens, ids))
        return ReferenceTokens(tokens, ids, shapes, notes)
