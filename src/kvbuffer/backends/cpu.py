from __future__ import annotations

from typing import Iterable

import numpy as np

from kvbuffer.backends.base import (
    BatchResult,
    batch_eviction_candidates,
    policy_batch,
    select_unpinned_victim,
    validate_batch_positions,
)
from kvbuffer.policies import ReplacementPolicy, create_policy


class CpuKvBuffer:
    def __init__(
        self,
        kv_cache: np.ndarray,
        buffer_size: int,
        policy_name: str,
        seed: int,
        trace_positions: Iterable[Iterable[int]] = (),
    ) -> None:
        if kv_cache.ndim != 2:
            raise ValueError("kv_cache must be a 2-D array")
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self.kv_cache = kv_cache
        self.buffer_size = int(buffer_size)
        self.kv_width = int(kv_cache.shape[1])
        self.kv_slots = np.empty((self.buffer_size, self.kv_width), dtype=kv_cache.dtype)
        self.position_to_slot: dict[int, int] = {}
        self.slot_to_position: list[int | None] = [None] * self.buffer_size
        self.free_slots: list[int] = list(range(self.buffer_size))
        self.buffer_positions: set[int] = set()
        self.policy: ReplacementPolicy = create_policy(
            policy_name,
            seed=seed,
            trace_positions=trace_positions,
        )
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.request_index = 0
        self.misses_per_step: list[int] = []
        self.unique_requested: set[int] = set()

    def prepare_positions(self, positions: Iterable[int] | np.ndarray) -> np.ndarray:
        return np.asarray(positions)

    def ensure_on_device(self, positions: Iterable[int] | np.ndarray) -> BatchResult:
        position_array, requested = validate_batch_positions(
            positions,
            seq_len=int(self.kv_cache.shape[0]),
            buffer_size=self.buffer_size,
        )

        slot_indices = np.empty(position_array.shape[0], dtype=np.int64)
        hits = 0
        misses = 0
        evictions = 0
        self.unique_requested.update(requested)
        eviction_candidates = batch_eviction_candidates(
            self.buffer_positions,
            requested,
        )

        with policy_batch(
            self.policy,
            self.buffer_positions,
            eviction_candidates,
            step=self.request_index,
        ):
            for index, raw_position in enumerate(position_array):
                position = int(raw_position)
                slot = self.position_to_slot.get(position)

                if slot is not None:
                    hits += 1
                    self.hits += 1
                    self.policy.on_access(
                        position,
                        step=self.request_index,
                        hit=True,
                    )
                    slot_indices[index] = slot
                    self.request_index += 1
                    continue

                slot, evicted = self._allocate_slot(eviction_candidates)
                evictions += int(evicted)
                misses += 1
                self.misses += 1
                self.kv_slots[slot] = self.kv_cache[position]
                self.position_to_slot[position] = slot
                self.slot_to_position[slot] = position
                self.buffer_positions.add(position)
                self.policy.on_load(position, step=self.request_index)
                self.policy.on_access(
                    position,
                    step=self.request_index,
                    hit=False,
                )
                slot_indices[index] = slot
                self.request_index += 1

        self.evictions += evictions
        self.misses_per_step.append(misses)
        return BatchResult(
            slot_indices=slot_indices,
            topk_kv=self.kv_slots[slot_indices],
            hits=hits,
            misses=misses,
            evictions=evictions,
            step_misses=misses,
            device="cpu",
        )

    def _allocate_slot(
        self,
        eviction_candidates: set[int],
    ) -> tuple[int, bool]:
        if self.free_slots:
            return self.free_slots.pop(), False

        victim = select_unpinned_victim(
            self.policy,
            self.buffer_positions,
            eviction_candidates,
            step=self.request_index,
        )
        slot = self.position_to_slot.pop(victim)
        self.slot_to_position[slot] = None
        self.buffer_positions.remove(victim)
        on_evict = getattr(self.policy, "on_evict", None)
        if on_evict is not None:
            on_evict(victim, step=self.request_index)
        return slot, True
