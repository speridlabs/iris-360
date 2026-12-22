"""A small bounded cache of conditioning tensors, so a repeated prompt or photograph is encoded once."""

from __future__ import annotations

import threading
from collections import OrderedDict

import torch

type Tensors = tuple[torch.Tensor, ...]


class Cache:
    """Least-recently-used cache of CPU tensor tuples, bounded in entries and bytes; thread-safe.

    `get` hands out private clones, so a caller may modify what it receives.

    Args:
        entries: Largest number of entries kept.
        max_bytes: Largest number of bytes kept.
    """

    def __init__(self, entries: int = 32, max_bytes: int = 512 << 20) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.entries, self.max_bytes = entries, max_bytes
        self._items: OrderedDict[str, Tensors] = OrderedDict()
        self._lock = threading.Lock()
        self.bytes = 0

    def get(self, key: str) -> Tensors | None:
        """Return clones of the tensors stored under `key`, or None."""
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            self._items.move_to_end(key)
            return tuple(tensor.clone() for tensor in item)

    def put(self, key: str, tensors: Tensors) -> None:
        """Store CPU copies of `tensors` under `key`, evicting the least recently used entries to make room.

        An item larger than the whole cache is not stored.
        """
        size = _bytes(tensors)
        if not self.entries or not self.max_bytes or size > self.max_bytes:
            return
        copied = tuple(tensor.detach().to("cpu", copy=True).contiguous() for tensor in tensors)
        with self._lock:
            previous = self._items.pop(key, None)
            if previous is not None:
                self.bytes -= _bytes(previous)
            while self._items and (self.bytes + size > self.max_bytes or len(self._items) >= self.entries):
                self.bytes -= _bytes(self._items.popitem(last=False)[1])
            self._items[key] = copied
            self.bytes += size

    def clear(self) -> None:
        """Remove every entry."""
        with self._lock:
            self._items.clear()
            self.bytes = 0

    def __len__(self) -> int:
        """Return the number of entries held."""
        return len(self._items)


def _bytes(tensors: Tensors) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
