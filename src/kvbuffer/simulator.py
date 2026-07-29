from __future__ import annotations

import numpy as np

from kvbuffer.backends.base import (
    KvBufferBackend,
    batch_eviction_candidates,
    policy_batch,
    select_unpinned_victim,
)
from kvbuffer.config import SimulatorCosts
from kvbuffer.metrics import summarize_metrics
from kvbuffer.policies import create_policy


def simulate_trace(
    positions: np.ndarray,
    buffer_size: int,
    policy_name: str,
    kv_bytes_per_token: int,
    seed: int,
    costs: SimulatorCosts | None = None,
) -> dict[str, float | int]:
    if positions.ndim != 2:
        raise ValueError("positions must be a 2-D array")
    if buffer_size <= 0:
        raise ValueError("buffer_size must be positive")
    if kv_bytes_per_token <= 0:
        raise ValueError("kv_bytes_per_token must be positive")

    costs = costs or SimulatorCosts()
    trace_positions = positions if policy_name == "oracle_next_use" else ()
    policy = create_policy(policy_name, seed=seed, trace_positions=trace_positions)
    buffer: set[int] = set()
    hits = 0
    misses = 0
    evictions = 0
    misses_per_step: list[int] = []
    unique_requested: set[int] = set()
    request_index = 0

    for row in positions:
        requested = frozenset(int(position) for position in row)
        if len(requested) > buffer_size:
            raise ValueError(
                f"batch has {len(requested)} unique positions but buffer capacity "
                f"is {buffer_size}"
            )
        eviction_candidates = batch_eviction_candidates(buffer, requested)
        step_misses = 0
        with policy_batch(
            policy,
            buffer,
            eviction_candidates,
            step=request_index,
        ):
            for raw_position in row:
                position = int(raw_position)
                unique_requested.add(position)
                if position in buffer:
                    hits += 1
                    policy.on_access(position, step=request_index, hit=True)
                    request_index += 1
                    continue

                misses += 1
                step_misses += 1
                if len(buffer) >= buffer_size:
                    victim = select_unpinned_victim(
                        policy,
                        buffer,
                        eviction_candidates,
                        step=request_index,
                    )
                    buffer.remove(victim)
                    on_evict = getattr(policy, "on_evict", None)
                    if on_evict is not None:
                        on_evict(victim, step=request_index)
                    evictions += 1
                buffer.add(position)
                policy.on_load(position, step=request_index)
                policy.on_access(position, step=request_index, hit=False)
                request_index += 1
        misses_per_step.append(step_misses)

    return summarize_metrics(
        total_requests=int(positions.size),
        hits=hits,
        misses=misses,
        evictions=evictions,
        unique_positions=len(unique_requested),
        misses_per_step=misses_per_step,
        kv_bytes_per_token=kv_bytes_per_token,
        costs=costs,
    )


def simulate_trace_with_backend(
    positions: np.ndarray,
    backend: KvBufferBackend,
    kv_bytes_per_token: int,
    costs: SimulatorCosts | None = None,
) -> dict[str, float | int]:
    if positions.ndim != 2:
        raise ValueError("positions must be a 2-D array")
    if kv_bytes_per_token <= 0:
        raise ValueError("kv_bytes_per_token must be positive")

    costs = costs or SimulatorCosts()
    for row in positions:
        device_positions = backend.prepare_positions(row)
        backend.ensure_on_device(device_positions)

    return summarize_metrics(
        total_requests=int(positions.size),
        hits=backend.hits,
        misses=backend.misses,
        evictions=backend.evictions,
        unique_positions=len(backend.unique_requested),
        misses_per_step=backend.misses_per_step,
        kv_bytes_per_token=kv_bytes_per_token,
        costs=costs,
    )
