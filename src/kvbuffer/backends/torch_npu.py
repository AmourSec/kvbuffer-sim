from __future__ import annotations

import importlib
from typing import Any, Iterable

import numpy as np

from kvbuffer.backends.base import (
    BatchResult,
    batch_eviction_candidates,
    policy_batch,
    select_unpinned_victim,
    validate_batch_positions,
)
from kvbuffer.policies import ReplacementPolicy, create_policy


def _load_torch() -> Any:
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("torch_npu")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "torch_npu backend requires torch and torch_npu installed on the NPU server"
        ) from exc

    if not hasattr(torch, "npu"):
        raise RuntimeError("torch_npu backend requires torch.npu support")
    if not torch.npu.is_available():
        raise RuntimeError("torch_npu backend requires an available NPU device")
    return torch


def _torch_dtype_for(torch: Any, logical_dtype: str) -> Any:
    if logical_dtype == "float16":
        return torch.float16
    if logical_dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported logical dtype: {logical_dtype}")


class TorchNpuKvBuffer:
    def __init__(
        self,
        kv_cache: np.ndarray,
        buffer_size: int,
        policy_name: str,
        seed: int,
        device: str = "npu:0",
        trace_positions: Iterable[Iterable[int]] = (),
        logical_dtype: str = "float16",
    ) -> None:
        if kv_cache.ndim != 2:
            raise ValueError("kv_cache must be a 2-D array")
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")

        self.torch = _load_torch()
        self.kv_cache = kv_cache
        self.buffer_size = int(buffer_size)
        self.kv_width = int(kv_cache.shape[1])
        self.device = device
        self.logical_dtype = logical_dtype
        self.dtype = _torch_dtype_for(self.torch, logical_dtype)
        self.kv_slots = self.torch.empty(
            (self.buffer_size, self.kv_width),
            dtype=self.dtype,
            device=self.device,
        )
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

    def prepare_positions(self, positions: Any) -> Any:
        if hasattr(positions, "detach"):
            return positions.to(device=self.device, dtype=self.torch.long)
        position_array = np.asarray(positions)
        if position_array.ndim != 1:
            raise ValueError("positions must be a 1-D array")
        return self.torch.tensor(
            position_array.astype(np.int64, copy=False),
            dtype=self.torch.long,
            device=self.device,
        )

    def ensure_on_device(self, positions: Any) -> BatchResult:
        cpu_positions = self._positions_to_cpu_array(positions)
        cpu_positions, requested = validate_batch_positions(
            cpu_positions,
            seq_len=int(self.kv_cache.shape[0]),
            buffer_size=self.buffer_size,
        )

        slot_indices_cpu = np.empty(cpu_positions.shape[0], dtype=np.int64)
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
            for index, raw_position in enumerate(cpu_positions):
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
                    slot_indices_cpu[index] = slot
                    self.request_index += 1
                    continue

                slot, evicted = self._allocate_slot(eviction_candidates)
                evictions += int(evicted)
                misses += 1
                self.misses += 1
                self._copy_row_to_slot(position, slot)
                self.position_to_slot[position] = slot
                self.slot_to_position[slot] = position
                self.buffer_positions.add(position)
                self.policy.on_load(position, step=self.request_index)
                self.policy.on_access(
                    position,
                    step=self.request_index,
                    hit=False,
                )
                slot_indices_cpu[index] = slot
                self.request_index += 1

        self.evictions += evictions
        self.misses_per_step.append(misses)
        slot_indices = self.torch.tensor(
            slot_indices_cpu,
            dtype=self.torch.long,
            device=self.device,
        )
        return BatchResult(
            slot_indices=slot_indices,
            topk_kv=self.kv_slots.index_select(0, slot_indices),
            hits=hits,
            misses=misses,
            evictions=evictions,
            step_misses=misses,
            device=self.device,
        )

    def _positions_to_cpu_array(self, positions: Any) -> np.ndarray:
        if hasattr(positions, "detach"):
            return positions.detach().to("cpu").numpy()
        return np.asarray(positions)

    def _copy_row_to_slot(self, position: int, slot: int) -> None:
        if self.logical_dtype == "bfloat16":
            row = np.array(self.kv_cache[position], dtype=np.uint16, copy=True)
            row_tensor = self.torch.from_numpy(row).view(self.torch.bfloat16)
            row_tensor = row_tensor.to(device=self.device)
        else:
            row = np.array(self.kv_cache[position], dtype=np.float16, copy=True)
            row_tensor = self.torch.from_numpy(row).to(
                device=self.device,
                dtype=self.torch.float16,
            )
        self.kv_slots[slot].copy_(row_tensor)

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
