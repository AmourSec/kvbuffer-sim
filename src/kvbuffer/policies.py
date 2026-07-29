from __future__ import annotations

from collections import OrderedDict
import heapq
import random
from typing import Iterable, Protocol

import numpy as np


class ReplacementPolicy(Protocol):
    def on_load(self, position: int, step: int) -> None:
        pass

    def on_access(self, position: int, step: int, hit: bool) -> None:
        pass

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        pass


class LruPolicy:
    def __init__(self) -> None:
        self.last_seen: OrderedDict[int, int] = OrderedDict()
        self._latest_step = -1

    def _touch(self, position: int, step: int) -> None:
        if step < self._latest_step:
            raise ValueError("LRU steps must be non-decreasing")
        self._latest_step = step
        self.last_seen.pop(position, None)
        self.last_seen[position] = step

    def on_load(self, position: int, step: int) -> None:
        self._touch(position, step)

    def on_access(self, position: int, step: int, hit: bool) -> None:
        self._touch(position, step)

    def on_evict(self, position: int, step: int) -> None:
        self.last_seen.pop(position, None)

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        candidates = (
            residents if eligible_candidates is None else eligible_candidates
        )
        oldest_step: int | None = None
        oldest_position: int | None = None
        for position, last_seen in self.last_seen.items():
            if oldest_step is not None and last_seen > oldest_step:
                break
            if position not in candidates:
                continue
            if oldest_step is None:
                oldest_step = last_seen
                oldest_position = position
            elif position < oldest_position:
                oldest_position = position
        if oldest_position is None:
            raise RuntimeError("missing policy state for eviction")
        return oldest_position


class LfuPolicy:
    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.last_seen: dict[int, int] = {}
        self._batch_candidates: set[int] | None = None
        self._batch_heap: list[tuple[int, int, int]] = []

    def on_load(self, position: int, step: int) -> None:
        self.counts[position] = self.counts.get(position, 0) + 1
        self.last_seen[position] = step

    def on_access(self, position: int, step: int, hit: bool) -> None:
        if hit:
            self.counts[position] = self.counts.get(position, 0) + 1
        self.last_seen[position] = step

    def on_evict(self, position: int, step: int) -> None:
        self.counts.pop(position, None)
        self.last_seen.pop(position, None)

    def begin_batch(
        self,
        residents: set[int],
        eligible_candidates: set[int],
        *,
        step: int,
    ) -> None:
        try:
            self._batch_heap = [
                (
                    self.counts[position],
                    self.last_seen[position],
                    position,
                )
                for position in eligible_candidates
            ]
        except KeyError as error:
            self._batch_candidates = None
            self._batch_heap = []
            raise RuntimeError("missing policy state for eviction") from error
        heapq.heapify(self._batch_heap)
        self._batch_candidates = eligible_candidates

    def end_batch(self) -> None:
        self._batch_candidates = None
        self._batch_heap = []

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        candidates = (
            residents if eligible_candidates is None else eligible_candidates
        )
        if (
            eligible_candidates is not None
            and eligible_candidates is self._batch_candidates
        ):
            while self._batch_heap:
                count, last_seen, position = heapq.heappop(self._batch_heap)
                if (
                    position in candidates
                    and position in residents
                    and self.counts.get(position) == count
                    and self.last_seen.get(position) == last_seen
                ):
                    return position
            raise RuntimeError("missing policy state for eviction batch")
        try:
            return min(
                candidates,
                key=lambda position: (
                    self.counts[position],
                    self.last_seen[position],
                    position,
                ),
            )
        except (KeyError, ValueError) as error:
            raise RuntimeError("missing policy state for eviction") from error


class FifoPolicy:
    _PRIORITY_HEAP_MIN_SIZE = 64
    _PRIORITY_HEAP_RESIDENT_MULTIPLIER = 4

    def __init__(self) -> None:
        self.loaded_at: dict[int, int] = {}
        self.heap: list[tuple[int, int]] = []
        self._batch_candidates: set[int] | None = None
        self._batch_heap: list[tuple[int, int]] = []

    def on_load(self, position: int, step: int) -> None:
        self.loaded_at[position] = step
        heapq.heappush(self.heap, (step, position))
        self._compact_priority_heap_if_needed()

    def on_access(self, position: int, step: int, hit: bool) -> None:
        return None

    def on_evict(self, position: int, step: int) -> None:
        self.loaded_at.pop(position, None)
        self._compact_priority_heap_if_needed()

    @property
    def priority_heap_limit(self) -> int:
        return max(
            self._PRIORITY_HEAP_MIN_SIZE,
            self._PRIORITY_HEAP_RESIDENT_MULTIPLIER * len(self.loaded_at),
        )

    def _compact_priority_heap_if_needed(self) -> None:
        if len(self.heap) <= self.priority_heap_limit:
            return
        self.heap = [
            (loaded_at, position)
            for position, loaded_at in self.loaded_at.items()
        ]
        heapq.heapify(self.heap)

    def begin_batch(
        self,
        residents: set[int],
        eligible_candidates: set[int],
        *,
        step: int,
    ) -> None:
        try:
            self._batch_heap = [
                (self.loaded_at[position], position)
                for position in eligible_candidates
            ]
        except KeyError as error:
            self._batch_candidates = None
            self._batch_heap = []
            raise RuntimeError("missing policy state for eviction") from error
        heapq.heapify(self._batch_heap)
        self._batch_candidates = eligible_candidates

    def end_batch(self) -> None:
        self._batch_candidates = None
        self._batch_heap = []

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        has_explicit_candidates = eligible_candidates is not None
        candidates = (
            residents if eligible_candidates is None else eligible_candidates
        )
        if (
            eligible_candidates is not None
            and eligible_candidates is self._batch_candidates
        ):
            while self._batch_heap:
                loaded_at, position = heapq.heappop(self._batch_heap)
                if (
                    position in candidates
                    and position in residents
                    and self.loaded_at.get(position) == loaded_at
                ):
                    return position
            raise RuntimeError("missing policy state for eviction batch")
        deferred: list[tuple[int, int]] = []
        while self.heap:
            loaded_at, position = heapq.heappop(self.heap)
            if self.loaded_at.get(position) != loaded_at:
                continue
            if position not in residents and has_explicit_candidates:
                self.loaded_at.pop(position, None)
                continue
            if position in candidates:
                for entry in deferred:
                    heapq.heappush(self.heap, entry)
                return position
            deferred.append((loaded_at, position))
        for entry in deferred:
            heapq.heappush(self.heap, entry)
        raise RuntimeError("missing policy state for eviction heap")


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.positions: list[int] = []
        self.indices: dict[int, int] = {}
        self._batch_candidates: set[int] | None = None
        self._batch_order: list[int] = []
        self._batch_cursor = 0
        self._batch_shuffled = False

    def on_load(self, position: int, step: int) -> None:
        if position in self.indices:
            return
        self.indices[position] = len(self.positions)
        self.positions.append(position)

    def on_access(self, position: int, step: int, hit: bool) -> None:
        return None

    def on_evict(self, position: int, step: int) -> None:
        index = self.indices.pop(position, None)
        if index is None:
            return
        last_position = self.positions.pop()
        if index == len(self.positions):
            return
        self.positions[index] = last_position
        self.indices[last_position] = index

    def begin_batch(
        self,
        residents: set[int],
        eligible_candidates: set[int],
        *,
        step: int,
    ) -> None:
        self._batch_candidates = eligible_candidates
        self._batch_order = sorted(eligible_candidates)
        self._batch_cursor = 0
        self._batch_shuffled = False

    def end_batch(self) -> None:
        self._batch_candidates = None
        self._batch_order = []
        self._batch_cursor = 0
        self._batch_shuffled = False

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        candidates = (
            residents if eligible_candidates is None else eligible_candidates
        )
        if not candidates:
            raise RuntimeError("no eligible policy candidate for eviction")
        if (
            eligible_candidates is not None
            and eligible_candidates is self._batch_candidates
        ):
            if not self._batch_shuffled:
                self.rng.shuffle(self._batch_order)
                self._batch_shuffled = True
            while self._batch_cursor < len(self._batch_order):
                position = self._batch_order[self._batch_cursor]
                self._batch_cursor += 1
                if position in candidates and position in residents:
                    return position
            raise RuntimeError("missing policy state for eviction batch")
        return self.rng.choice(sorted(candidates))


class OracleNextUsePolicy:
    _PRIORITY_HEAP_MIN_SIZE = 64
    _PRIORITY_HEAP_RESIDENT_MULTIPLIER = 4

    def __init__(
        self,
        trace_positions: Iterable[Iterable[int]] | np.ndarray,
    ) -> None:
        flat_positions = self._flatten_trace_positions(trace_positions)
        if flat_positions.size and np.any(flat_positions < 0):
            raise ValueError("oracle trace positions must be non-negative")

        if flat_positions.size:
            counts = np.bincount(flat_positions)
            self.future_offsets = np.empty(counts.size + 1, dtype=np.int64)
            self.future_offsets[0] = 0
            np.cumsum(counts, out=self.future_offsets[1:])
            request_index_dtype = (
                np.uint32
                if flat_positions.size <= np.iinfo(np.uint32).max
                else np.uint64
            )
            self.future_request_indices = np.argsort(
                flat_positions,
                kind="stable",
            ).astype(request_index_dtype, copy=False)
        else:
            self.future_offsets = np.zeros(1, dtype=np.int64)
            self.future_request_indices = np.empty(0, dtype=np.uint32)

        self.next_use: dict[int, int] = {}
        self.heap: list[tuple[int, int]] = []
        self._batch_candidates: set[int] | None = None
        self._batch_heap: list[tuple[int, int]] = []

    @staticmethod
    def _flatten_trace_positions(
        trace_positions: Iterable[Iterable[int]] | np.ndarray,
    ) -> np.ndarray:
        if isinstance(trace_positions, np.ndarray):
            if trace_positions.dtype.kind not in {"i", "u"}:
                raise TypeError("oracle trace positions must contain integers")
            return trace_positions.reshape(-1)
        return np.fromiter(
            (
                int(position)
                for row in trace_positions
                for position in row
            ),
            dtype=np.int64,
        )

    @property
    def priority_heap_limit(self) -> int:
        return max(
            self._PRIORITY_HEAP_MIN_SIZE,
            self._PRIORITY_HEAP_RESIDENT_MULTIPLIER * len(self.next_use),
        )

    def on_load(self, position: int, step: int) -> None:
        self._update_next_use(position, step)

    def on_access(self, position: int, step: int, hit: bool) -> None:
        self._update_next_use(position, step)

    def on_evict(self, position: int, step: int) -> None:
        self.next_use.pop(position, None)
        self._compact_priority_heap_if_needed()

    def _next_use(self, position: int, step: int) -> int:
        if position < 0 or position + 1 >= self.future_offsets.size:
            return 10**18
        start = int(self.future_offsets[position])
        stop = int(self.future_offsets[position + 1])
        indices = self.future_request_indices[start:stop]
        index = int(np.searchsorted(indices, step, side="right"))
        if index >= indices.size:
            return 10**18
        return int(indices[index])

    def _update_next_use(self, position: int, step: int) -> None:
        next_use = self._next_use(position, step)
        self.next_use[position] = next_use
        heapq.heappush(self.heap, (-next_use, position))
        self._compact_priority_heap_if_needed()

    def _compact_priority_heap_if_needed(self) -> None:
        if len(self.heap) <= self.priority_heap_limit:
            return
        self.heap = [
            (-next_use, position)
            for position, next_use in self.next_use.items()
        ]
        heapq.heapify(self.heap)

    def begin_batch(
        self,
        residents: set[int],
        eligible_candidates: set[int],
        *,
        step: int,
    ) -> None:
        try:
            self._batch_heap = [
                (-self.next_use[position], position)
                for position in eligible_candidates
            ]
        except KeyError as error:
            self._batch_candidates = None
            self._batch_heap = []
            raise RuntimeError("missing policy state for eviction") from error
        heapq.heapify(self._batch_heap)
        self._batch_candidates = eligible_candidates

    def end_batch(self) -> None:
        self._batch_candidates = None
        self._batch_heap = []

    def evict(
        self,
        residents: set[int],
        step: int,
        *,
        eligible_candidates: set[int] | None = None,
    ) -> int:
        has_explicit_candidates = eligible_candidates is not None
        candidates = (
            residents if eligible_candidates is None else eligible_candidates
        )
        if (
            eligible_candidates is not None
            and eligible_candidates is self._batch_candidates
        ):
            while self._batch_heap:
                negative_next_use, position = heapq.heappop(self._batch_heap)
                next_use = -negative_next_use
                if (
                    position in candidates
                    and position in residents
                    and self.next_use.get(position) == next_use
                ):
                    return position
            raise RuntimeError("missing policy state for eviction batch")
        deferred: list[tuple[int, int]] = []
        while self.heap:
            negative_next_use, position = heapq.heappop(self.heap)
            next_use = -negative_next_use
            if self.next_use.get(position) != next_use:
                continue
            if position not in residents and has_explicit_candidates:
                self.next_use.pop(position, None)
                continue
            if position in candidates:
                for entry in deferred:
                    heapq.heappush(self.heap, entry)
                return position
            deferred.append((negative_next_use, position))
        for entry in deferred:
            heapq.heappush(self.heap, entry)
        raise RuntimeError("missing policy state for eviction heap")


def create_policy(
    name: str,
    seed: int,
    trace_positions: Iterable[Iterable[int]] | np.ndarray,
) -> ReplacementPolicy:
    if name == "lru":
        return LruPolicy()
    if name == "lfu":
        return LfuPolicy()
    if name == "fifo":
        return FifoPolicy()
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "oracle_next_use":
        return OracleNextUsePolicy(trace_positions=trace_positions)
    raise ValueError(f"unknown policy {name!r}")
