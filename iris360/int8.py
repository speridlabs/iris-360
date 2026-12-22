"""Weights stored in 8 bits, one scale per output row, computed in bfloat16.

A linear layer's weight ``W`` (one row per output feature) is stored as the signed bytes ``Q = round(W / s)`` with
one scale ``s`` per row: the smallest bfloat16 value with ``max|W| / s <= 127``, so a uniform grid per row and a scale
bfloat16 holds exactly. The layer computes ``(x @ Q.T) * s + b``: the byte weight is widened to the input's dtype for
the product and the scale multiplies the output, so no card needs 8-bit arithmetic. Activations, biases, norms,
embedders and small weights stay in bfloat16.

A folder in this format keeps the tensor names and shards of its source. Each converted weight gains a sibling tensor
``<name>_scale``, and ``weights8.json`` records the format and the conversion's error. The files decide which layers
are 8-bit: `prepare` turns exactly those linear layers of a blank module into `ScaledLinear`, so its state dict
matches the folder strictly, and refuses a folder whose marker and tensors disagree.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Final, override

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional

from iris360.errors import IncompatibleWeightsError
from iris360.utils.loading import INDEX_SUFFIX, safetensors_map, stored_bytes

if TYPE_CHECKING:
    from collections.abc import Container
    from pathlib import Path

type Marker = dict[str, float | int | str]

MARKER: Final = "weights8.json"
"""The file that marks a folder of 8-bit weights."""

FORMAT: Final = "row-scaled-8bit/1"
ELEMENT: Final = "int8"
SCALE_SUFFIX: Final = "_scale"
TOP: Final = 127.0
"""The largest magnitude of a stored byte."""

MINIMUM_ELEMENTS: Final = 1 << 20
"""Smaller weights stay in bfloat16: a rounding error of the total, and often the most sensitive."""

KEPT: Final = re.compile(r"(embed|norm|proj_out|time|guidance)")
"""Names that stay in bfloat16: the embedders of the inputs, the norms, the output projection, the time and guidance
paths."""


class ScaledLinear(nn.Module):
    """A linear layer whose weight is stored in 8 bits with one scale per output row.

    Args:
        in_features: Input width.
        out_features: Output width.
        bias: Whether the layer has a bias.

    Example:
        >>> layer = ScaledLinear(4, 2, bias=False)
        >>> layer.weight.dtype
        torch.int8
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool) -> None:
        """Initialize empty, on the meta device; loading assigns the stored tensors."""
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        meta = torch.device("meta")
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.int8, device=meta), requires_grad=False
        )
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.bfloat16, device=meta))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16, device=meta), requires_grad=False)
            if bias
            else None
        )

    weight_scale: torch.Tensor

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer in the input's dtype.

        Args:
            x: ``(..., in_features)``.

        Returns:
            ``(..., out_features)``.
        """
        out = functional.linear(x, self.weight.to(x.dtype)) * self.weight_scale.to(x.dtype)
        return out if self.bias is None else out + self.bias.to(x.dtype)

    @override
    def extra_repr(self) -> str:
        """Describe the layer's widths."""
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def converts(name: str, shape: tuple[int, ...], *, minimum: int = MINIMUM_ELEMENTS) -> bool:
    """Tell whether a tensor is stored in 8 bits: a large two-dimensional weight outside the kept names.

    Args:
        name: The tensor's name.
        shape: Its shape.
        minimum: The fewest elements a converted weight has.

    Returns:
        Whether the conversion stores it in 8 bits.
    """
    return (
        len(shape) == 2  # noqa: PLR2004  a matrix
        and name.endswith(".weight")
        and shape[0] * shape[1] >= minimum
        and not KEPT.search(name)
    )


def store_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Store one weight in 8 bits.

    Args:
        weight: ``(out_features, in_features)``, floating point.

    Returns:
        The byte weight and its ``(out_features,)`` float32 scale, every value exact in bfloat16. Each element is off
        by at most half its row's scale.
    """
    wide = weight.float()
    peak = wide.abs().amax(dim=1).clamp_min(1e-30)
    scale = (peak / TOP).to(torch.bfloat16)
    larger = torch.nextafter(scale, torch.full_like(scale, float("inf")))
    scale = torch.where(peak / scale.float() > TOP, larger, scale).float()
    return torch.round(wide / scale[:, None]).clamp_(-TOP, TOP).to(torch.int8), scale


def relative_error(weight: torch.Tensor, stored: torch.Tensor, scale: torch.Tensor) -> float:
    """Return ``|W - Q s| / |W|`` (Frobenius) of one converted weight."""
    wide = weight.float()
    return float((stored.float() * scale[:, None] - wide).norm() / wide.norm().clamp_min(1e-30))


def widest(folder: Path, keep: Container[str] | None = None) -> int:
    """Return the bytes of the folder's largest 8-bit weight once widened to bfloat16, read from the headers alone.

    `ScaledLinear` widens one weight at a time for its product, so this is what 8-bit weights add to a working set.

    Args:
        folder: A folder of safetensors shards.
        keep: The tensor names a model loads from it (a cut encoder loads some); None for all.

    Returns:
        The bytes; 0 for a folder of full-precision weights.
    """
    if not stored(folder):
        return 0
    located = {name: shard for name, shard in safetensors_map(folder).items() if keep is None or name in keep}
    sizes: dict[str, int] = {}
    for shard in {located[name] for name in located if name.endswith(SCALE_SUFFIX)}:
        sizes.update(stored_bytes(folder / shard))
    eight = [sizes[name.removesuffix(SCALE_SUFFIX)] for name in located if name.endswith(".weight" + SCALE_SUFFIX)]
    return 2 * max(eight, default=0)


def convert(source: Path, target: Path, *, device: torch.device, minimum: int = MINIMUM_ELEMENTS) -> Marker:
    """Write the 8-bit copy of a safetensors folder: the same shards and names, converted weights and their scales.

    The release's conversion tool calls it for each transformer and the text encoder; it is not part of the API.

    Args:
        source: A folder of safetensors shards (with their index, a configuration and other small files).
        target: The folder to write; small files are copied, the index gains the scales.
        device: Where the conversion runs.
        minimum: The fewest elements a converted weight has.

    Returns:
        The marker written as ``weights8.json``: format, counts, bytes, and the mean and worst relative error.
    """
    target.mkdir(parents=True, exist_ok=True)
    index_file = next(source.glob(f"*{INDEX_SUFFIX}"), None)
    index = json.loads(index_file.read_text()) if index_file is not None else None
    errors: list[float] = []
    for shard in sorted(source.glob("*.safetensors")):
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device=str(device)) as tensors:
            metadata = tensors.metadata()
            for name in tensors.keys():  # noqa: SIM118  a safetensors handle, not a dict
                tensor = tensors.get_tensor(name)
                if not converts(name, tuple(tensor.shape), minimum=minimum):
                    out[name] = tensor.cpu()
                    continue
                small, scale = store_rows(tensor)
                errors.append(relative_error(tensor, small, scale))
                out[name], out[name + SCALE_SUFFIX] = small.cpu(), scale.cpu()
                if index is not None:
                    index["weight_map"][name + SCALE_SUFFIX] = shard.name
        save_file(out, str(target / shard.name), metadata=metadata)
    for file in source.iterdir():
        if file.is_file() and file.suffix != ".safetensors" and file != index_file:
            (target / file.name).write_bytes(file.read_bytes())
    if index is not None and index_file is not None:
        (target / index_file.name).write_text(json.dumps(index, indent=2) + "\n")
    marker: Marker = {
        "format": FORMAT,
        "element": ELEMENT,
        "converted": len(errors),
        "bytes": sum(file.stat().st_size for file in target.glob("*.safetensors")),
        "source_bytes": sum(file.stat().st_size for file in source.glob("*.safetensors")),
        "mean_relative_error": sum(errors) / max(len(errors), 1),
        "worst_relative_error": max(errors, default=0.0),
    }
    (target / MARKER).write_text(json.dumps(marker, indent=2) + "\n")
    return marker


def stored(folder: Path) -> bool:
    """Tell whether a folder holds 8-bit weights (its marker is there)."""
    return (folder / MARKER).is_file()


def prepare(module: nn.Module, folder: Path, names: set[str], *, prefix: str = "") -> set[str]:
    """Check a folder's 8-bit format and turn the module's matching linear layers into `ScaledLinear`.

    Args:
        module: A blank module (its linear layers still plain).
        folder: The folder it is loaded from.
        names: Every tensor name of the folder.
        prefix: What the folder's names carry in front of the module's own (a language model inside a wrapper).

    Returns:
        The module's names of the 8-bit weights, empty for a folder of full-precision weights. Layers the module does
        not have (a cut encoder) are skipped.

    Raises:
        IncompatibleWeightsError: The marker and the tensors disagree, the marker names another format, or a scale
            belongs to something that is not a linear layer.
    """
    scaled = sorted(name.removesuffix(SCALE_SUFFIX) for name in names if name.endswith(".weight" + SCALE_SUFFIX))
    check_marker(folder, len(scaled))
    eight: set[str] = set()
    for name in scaled:
        if not name.startswith(prefix):
            continue
        path = name[len(prefix) :].removesuffix(".weight")
        try:
            layer = module.get_submodule(path)
        except AttributeError:
            continue
        if type(layer) is not nn.Linear:
            msg = f"{folder}: {path} has a row scale but is not a linear layer"
            raise IncompatibleWeightsError(msg)
        parent, _, child = path.rpartition(".")
        # torch types a linear layer's bias as always present; a layer built with bias=False holds None.
        biased = dict(layer.named_parameters(recurse=False)).get("bias") is not None
        replacement = ScaledLinear(layer.in_features, layer.out_features, bias=biased)
        setattr(module.get_submodule(parent) if parent else module, child, replacement)
        eight.add(f"{path}.weight")
    return eight


def check_marker(folder: Path, scaled: int) -> None:
    """Refuse a folder whose marker and row scales disagree, or whose marker names another format.

    Args:
        folder: The folder.
        scaled: How many weights of the folder carry a row scale.

    Raises:
        IncompatibleWeightsError: Scales without a marker, a marker without scales or with another count, or a
            format this package does not read.
    """
    if not stored(folder):
        if scaled:
            msg = f"{folder} holds row scales but no {MARKER}: the copy is incomplete or not of this format"
            raise IncompatibleWeightsError(msg)
        return
    marker = json.loads((folder / MARKER).read_text())
    if marker.get("format") != FORMAT or marker.get("element") != ELEMENT:
        msg = f"{folder}/{MARKER} is {marker.get('format')} {marker.get('element')}; this package reads {FORMAT} int8"
        raise IncompatibleWeightsError(msg)
    if marker.get("converted") != scaled:
        msg = f"{folder}/{MARKER} lists {marker.get('converted')} 8-bit weights and the folder holds {scaled}"
        raise IncompatibleWeightsError(msg)


def loaded(name: str, tensor: torch.Tensor, dtype: torch.dtype, eight: set[str]) -> torch.Tensor:
    """Return a stored tensor as the module takes it: 8-bit weights as stored, floating point in `dtype`.

    Args:
        name: The tensor's name in the module.
        tensor: The stored tensor.
        dtype: The component's floating-point dtype (scales are exact in bfloat16).
        eight: The names of the 8-bit weights (`prepare`).

    Returns:
        The tensor to assign.

    Raises:
        IncompatibleWeightsError: An 8-bit weight is not stored as signed bytes.
    """
    if name in eight:
        if tensor.dtype != torch.int8:
            msg = f"{name} has a row scale but is stored as {tensor.dtype}, not int8"
            raise IncompatibleWeightsError(msg)
        return tensor
    return tensor.to(dtype) if tensor.is_floating_point() else tensor
