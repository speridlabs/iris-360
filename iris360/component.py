"""Base classes of the pipeline stages: fixed precision, typed calls and strict weight loading."""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Any, Self, cast, override

import torch
from diffusers.models.modeling_utils import ModelMixin
from torch import nn

from iris360 import int8
from iris360.errors import IncompatibleWeightsError, PanoramaError
from iris360.utils.loading import materialized, read, tensor_names

if TYPE_CHECKING:
    from pathlib import Path


class FixedPrecision(nn.Module):
    """A module whose dtypes are part of the recipe: moving it between devices is allowed, casting it raises.

    The transformer and the text encoder run in bfloat16 and the VAE in float32, as the weights expect; a cast would
    change every output without any error, so it is refused.
    """

    @override
    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Move the module to another device.

        Args:
            *args: Arguments of `torch.nn.Module.to`; a dtype or tensor among them is refused.
            **kwargs: Keyword arguments of `torch.nn.Module.to`.

        Returns:
            The module itself.

        Raises:
            PanoramaError: A dtype change was asked for.
        """
        if any(isinstance(value, torch.dtype | torch.Tensor) for value in (*args, *kwargs.values())):
            msg = "precision is fixed per component; move devices only"
            raise PanoramaError(msg)
        return super().to(*args, **kwargs)

    @override
    def half(self) -> Self:
        """Refuse a cast (precision is fixed)."""
        msg = "precision is fixed per component"
        raise PanoramaError(msg)

    @override
    def bfloat16(self) -> Self:
        """Refuse a cast (precision is fixed)."""
        msg = "precision is fixed per component"
        raise PanoramaError(msg)

    @override
    def float(self) -> Self:
        """Refuse a cast (precision is fixed)."""
        msg = "precision is fixed per component"
        raise PanoramaError(msg)

    @override
    def double(self) -> Self:
        """Refuse a cast (precision is fixed)."""
        msg = "precision is fixed per component"
        raise PanoramaError(msg)

    @override
    def type(self, dst_type: Any) -> Self:
        """Refuse a cast (precision is fixed)."""
        msg = "precision is fixed per component"
        raise PanoramaError(msg)


class Component[In, Out](FixedPrecision):
    """A typed stage of the pipeline; its device is wherever its weights live."""

    @property
    def device(self) -> torch.device:
        """The device of the stage's first parameter or buffer (CPU when it holds none)."""
        tensor: torch.Tensor | None = next(self.parameters(), None)
        if tensor is None:
            tensor = next(self.buffers(), None)
        return tensor.device if tensor is not None else torch.device("cpu")

    @override
    def forward(self, x: In) -> Out:
        """Run the stage.

        Args:
            x: The stage's input.

        Returns:
            The stage's output.
        """
        raise NotImplementedError

    @override
    def __call__(self, x: In, *args: object, **kwargs: object) -> Out:
        """Run the stage; typed like `forward`."""
        return cast("Out", super().__call__(x, *args, **kwargs))

    @staticmethod
    def load[M: ModelMixin](architecture: type[M], folder: Path, *, dtype: torch.dtype, device: torch.device) -> M:
        """Build a diffusers module from a safetensors folder, refusing any missing or unexpected tensor.

        A folder of 8-bit weights (`iris360.int8`) loads its converted layers as stored; the files decide which.

        Args:
            architecture: The diffusers class to build.
            folder: Folder with ``config.json`` and safetensors shards.
            dtype: Dtype every floating-point tensor is loaded in.
            device: Device the tensors are read onto.

        Returns:
            The module in evaluation mode with gradients off.

        Raises:
            IncompatibleWeightsError: The folder's tensors are not exactly the architecture's, or its 8-bit format is
                not consistent.
        """
        model = Component.blank(architecture, folder).requires_grad_(False)
        stored = tensor_names(folder)
        eight = int8.prepare(model, folder, stored)
        expected = set(model.state_dict())
        if expected != stored:
            msg = (
                f"{folder} does not match its architecture: missing "
                f"{sorted(expected - stored)[:3]}, unexpected {sorted(stored - expected)[:3]}"
            )
            raise IncompatibleWeightsError(msg)
        state = {key: int8.loaded(key, tensor, dtype, eight) for key, tensor in read(folder, device).items()}
        model.load_state_dict(state, strict=True, assign=True)
        materialized(model, folder)
        return model.eval()

    @staticmethod
    def blank[M: ModelMixin](architecture: type[M], folder: Path) -> M:
        """Build a diffusers module on the meta device from the folder's ``config.json``.

        Args:
            architecture: The diffusers class to build.
            folder: Folder with ``config.json``.

        Returns:
            The module, without storage.

        Raises:
            IncompatibleWeightsError: The configuration is missing.
        """
        path = folder / "config.json"
        if not path.exists():
            msg = f"{path} is missing"
            raise IncompatibleWeightsError(msg)
        accepted = inspect.signature(architecture.__init__).parameters
        config = {key: value for key, value in json.loads(path.read_text()).items() if key in accepted}
        with torch.device("meta"):
            return architecture(**config)
