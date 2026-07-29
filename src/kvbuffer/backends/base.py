from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

import numpy as np


@dataclass(frozen=True)
class BatchResult:
    slot_indices: Any
    topk_kv: Any
    hits: int
    misses: int
    evictions: int
    step_misses: int
    device: str


class KvBufferBackend(Protocol):
    kv_slots: Any
    position_to_slot: dict[int, int]
    hits: int
    misses: int
    evictions: int
    misses_per_step: list[int]
    unique_requested: set[int]

    def prepare_positions(self, positions: Any) -> Any:
        pass

    def ensure_on_device(self, positions: Any) -> BatchResult:
        pass


def validate_batch_positions(
    positions: Any,
    *,
    seq_len: int,
    buffer_size: int,
) -> tuple[np.ndarray, frozenset[int]]:
    position_array = np.asarray(positions)
    if position_array.ndim != 1:
        raise ValueError("positions must be a 1-D array")
    if position_array.dtype.kind not in {"i", "u"}:
        raise TypeError("positions must contain integers")

    normalized = position_array.astype(np.int64, copy=False)
    invalid = np.flatnonzero((normalized < 0) | (normalized >= seq_len))
    if invalid.size:
        position = int(normalized[int(invalid[0])])
        raise IndexError(
            f"position {position} is outside kv_cache range [0, {seq_len})"
        )

    requested = frozenset(int(position) for position in normalized)
    if len(requested) > buffer_size:
        raise ValueError(
            f"batch has {len(requested)} unique positions but buffer capacity "
            f"is {buffer_size}"
        )
    return normalized, requested


def select_unpinned_victim(
    policy: Any,
    residents: set[int],
    eligible_candidates: set[int],
    *,
    step: int,
) -> int:
    if not eligible_candidates:
        raise RuntimeError("no unpinned resident is available for eviction")
    victim = int(
        policy.evict(
            residents,
            step=step,
            eligible_candidates=eligible_candidates,
        )
    )
    if victim not in eligible_candidates or victim not in residents:
        raise RuntimeError("policy selected a pinned or non-resident eviction victim")
    eligible_candidates.remove(victim)
    return victim


def batch_eviction_candidates(
    residents: set[int],
    requested: frozenset[int],
) -> set[int]:
    return residents.difference(requested)


@contextmanager
def policy_batch(
    policy: Any,
    residents: set[int],
    eligible_candidates: set[int],
    *,
    step: int,
) -> Iterator[None]:
    begin_batch = getattr(policy, "begin_batch", None)
    end_batch = getattr(policy, "end_batch", None)
    if begin_batch is not None:
        begin_batch(
            residents,
            eligible_candidates,
            step=step,
        )
    try:
        yield
    finally:
        if end_batch is not None:
            end_batch()
