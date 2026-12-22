"""Moving components between host and card memory without losing their pinned host copies."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final

from torch import Tensor

if TYPE_CHECKING:
    from torch import nn

type HostTensors = dict[tuple[int, str], Tensor]

PIN_HEADROOM: Final = 13 * 2**30
"""Host memory a process needs beyond its pinned weights: offloading 27.9 GiB of pinned weights peaked at 40.3 GiB
resident on an RTX 4090 machine, and the same on a machine limited to 28.9 GiB was killed."""

LIMITS: Final = (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
"""Where a container's memory limit is read (cgroup v2, then v1)."""


def host_tensors(component: nn.Module) -> HostTensors:
    """Remember the host tensors of a component before it is copied to the card.

    Args:
        component: A component whose tensors are on the host.

    Returns:
        Every parameter's data and buffer, keyed by module identity and name.
    """
    kept: HostTensors = {}
    for module in component.modules():
        for name, parameter in module._parameters.items():
            if parameter is not None:
                kept[id(module), name] = parameter.data
        for name, buffer in module._buffers.items():
            if buffer is not None:
                kept[id(module), f"buffer:{name}"] = buffer
    return kept


def restore_tensors(component: nn.Module, kept: HostTensors) -> None:
    """Point a component back at its remembered host tensors, dropping the card copies.

    Restoring instead of copying back keeps the host tensors pinned and costs no transfer.
    """
    for module in component.modules():
        for name, parameter in module._parameters.items():
            if parameter is not None:
                parameter.data = kept[id(module), name]
        for name, buffer in module._buffers.items():
            if buffer is not None:
                module._buffers[name] = kept[id(module), f"buffer:{name}"]


def pin_tensors(component: nn.Module) -> None:
    """Move a component's host tensors into pinned (page-locked) memory for fast copies to the card."""
    for module in component.modules():
        for parameter in module._parameters.values():
            if parameter is not None and parameter.device.type == "cpu":
                parameter.data = parameter.data.pin_memory()
        for name, buffer in module._buffers.items():
            if buffer is not None and buffer.device.type == "cpu":
                module._buffers[name] = buffer.pin_memory()


def tensor_bytes(component: nn.Module) -> int:
    """Return the bytes of a component's parameters and buffers."""
    tensors = (*component.parameters(), *component.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def host_memory() -> int | None:
    """Return the bytes of memory this process may use: the machine's, or its container's limit when lower.

    Returns:
        The bytes, or None where neither can be read (not Linux, for instance).
    """
    sizes: list[int] = []
    with contextlib.suppress(AttributeError, ValueError, OSError):  # no sysconf, or no such name, off Linux
        sizes.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    for limit in LIMITS:
        try:
            text = limit.read_text().strip()
        except OSError:
            continue
        if text.isdigit():
            sizes.append(int(text))
    return min(sizes, default=None)


def can_pin(nbytes: int) -> bool:
    """Whether pinning `nbytes` of weights leaves this process the host memory it needs (unknown memory: yes)."""
    available = host_memory()
    return available is None or nbytes + PIN_HEADROOM <= available
