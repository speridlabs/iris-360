"""Parallel, strict reading of safetensors folders."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final

import torch
from safetensors import safe_open

from iris360.errors import IncompatibleWeightsError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

WORKERS: Final = 16
"""Shards read at the same time."""

INDEX_SUFFIX: Final = ".safetensors.index.json"

type Tensors = dict[str, torch.Tensor]


def safetensors_map(folder: Path) -> dict[str, str]:
    """Map every tensor name of a folder to the shard file that holds it.

    Args:
        folder: A folder of safetensors shards, with or without an index.

    Returns:
        Tensor name to file name.

    Raises:
        IncompatibleWeightsError: The folder holds no safetensors weights.
    """
    index = next(folder.glob(f"*{INDEX_SUFFIX}"), None)
    if index is not None:
        return dict(json.loads(index.read_text())["weight_map"])
    located: dict[str, str] = {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as stored:
            located.update(dict.fromkeys(stored.keys(), file.name))
    if not located:
        msg = f"{folder} holds no safetensors weights"
        raise IncompatibleWeightsError(msg)
    return located


def tensor_names(folder: Path) -> set[str]:
    """Return the names of every tensor a safetensors folder holds."""
    return set(safetensors_map(folder))


def stored_bytes(file: Path) -> dict[str, int]:
    """Read the size of every tensor of a shard from its header, without reading the tensors.

    Args:
        file: A safetensors file.

    Returns:
        Tensor name to size in bytes.

    Raises:
        IncompatibleWeightsError: The file is missing, or its header cannot be read.
    """
    if not file.is_file():
        msg = f"{file} is missing: the copy of the model repository is incomplete; download or copy the folder again"
        raise IncompatibleWeightsError(msg)
    try:
        with file.open("rb") as stored:
            length = int.from_bytes(stored.read(8), "little")
            header = json.loads(stored.read(length))
    except (OSError, ValueError) as error:
        msg = f"{file} has no readable safetensors header"
        raise IncompatibleWeightsError(msg) from error
    return {
        name: int(entry["data_offsets"][1]) - int(entry["data_offsets"][0])
        for name, entry in header.items()
        if name != "__metadata__"
    }


def read(
    folder: Path, device: torch.device, *, keep: Callable[[str], bool] | None = None, workers: int = WORKERS
) -> Tensors:
    """Read the tensors of a folder onto a device, several shards at a time.

    Args:
        folder: A folder of safetensors shards.
        device: Device the tensors are read onto.
        keep: Predicate on tensor names; None reads every tensor.
        workers: Shards read at the same time.

    Returns:
        Tensor name to tensor.
    """
    files: dict[str, list[str]] = {}
    for key, name in safetensors_map(folder).items():
        if keep is None or keep(key):
            files.setdefault(name, []).append(key)

    def load(name: str) -> Tensors:
        with safe_open(str(folder / name), framework="pt", device=str(device)) as stored:
            return {key: stored.get_tensor(key) for key in files[name]}

    tensors: Tensors = {}
    with ThreadPoolExecutor(max(1, min(workers, len(files)))) as pool:
        for part in pool.map(load, sorted(files)):
            tensors.update(part)
    return tensors


def materialized(module: torch.nn.Module, folder: Path) -> None:
    """Refuse a module that still holds tensors without storage after loading.

    Args:
        module: The loaded module.
        folder: The folder it was loaded from, for the message.

    Raises:
        IncompatibleWeightsError: A parameter or buffer is still on the meta device.
    """
    left = [name for name, tensor in (*module.named_parameters(), *module.named_buffers()) if tensor.is_meta]
    if left:
        msg = f"{folder} left {len(left)} tensors uninitialised, for instance {left[0]}"
        raise IncompatibleWeightsError(msg)


def folder_bytes(folder: Path) -> int:
    """Return the bytes of the safetensors files of a folder (what loading its weights costs in memory)."""
    return sum(file.stat().st_size for file in folder.glob("*.safetensors"))
