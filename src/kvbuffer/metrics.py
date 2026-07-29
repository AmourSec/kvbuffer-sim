from __future__ import annotations

import numpy as np

from kvbuffer.config import SimulatorCosts


def summarize_metrics(
    total_requests: int,
    hits: int,
    misses: int,
    evictions: int,
    unique_positions: int,
    misses_per_step: list[int],
    kv_bytes_per_token: int,
    costs: SimulatorCosts,
) -> dict[str, float | int]:
    misses_array = np.asarray(misses_per_step, dtype=np.float64)
    hit_rate = hits / total_requests if total_requests else 0.0
    latency_proxy = (
        hits * costs.hit_cost
        + misses * costs.ddr_load_cost
        + evictions * costs.eviction_cost
    )
    return {
        "total_requests": int(total_requests),
        "hits": int(hits),
        "misses": int(misses),
        "hit_rate": float(hit_rate),
        "ddr_loads": int(misses),
        "evictions": int(evictions),
        "unique_positions_requested": int(unique_positions),
        "estimated_ddr_bytes": int(misses * kv_bytes_per_token),
        "mean_misses_per_step": float(misses_array.mean()) if misses_array.size else 0.0,
        "misses_per_step_p50": float(np.percentile(misses_array, 50)) if misses_array.size else 0.0,
        "misses_per_step_p95": float(np.percentile(misses_array, 95)) if misses_array.size else 0.0,
        "misses_per_step_p99": float(np.percentile(misses_array, 99)) if misses_array.size else 0.0,
        "latency_proxy": float(latency_proxy),
    }
