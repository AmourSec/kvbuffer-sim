from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AccessTrace:
    positions: np.ndarray
    weights: np.ndarray
    query_positions: np.ndarray


def generate_access_trace(
    seq_len: int,
    topk: int,
    decode_steps: int,
    seed: int,
) -> AccessTrace:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if topk <= 0:
        raise ValueError("topk must be positive")
    if topk > seq_len:
        raise ValueError("topk must be less than or equal to seq_len")
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")

    rng = np.random.default_rng(seed)
    query_positions = np.linspace(seq_len // 2, seq_len - 1, decode_steps, dtype=np.int32)
    positions = np.empty((decode_steps, topk), dtype=np.int32)
    weights = np.empty((decode_steps, topk), dtype=np.float32)
    anchors = np.array(
        sorted({0, 1, 2, 32, 128, seq_len // 4, seq_len // 2, max(0, seq_len - 1024)}),
        dtype=np.int32,
    )

    for step, query in enumerate(query_positions):
        recent_count = max(1, topk // 2)
        anchor_count = max(1, topk // 5)
        burst_count = max(1, topk // 5)
        random_count = topk - recent_count - anchor_count - burst_count

        recent_start = max(0, int(query) - max(recent_count * 4, 64))
        recent_pool = np.arange(recent_start, int(query) + 1, dtype=np.int32)
        recent = rng.choice(recent_pool, size=min(recent_count, recent_pool.size), replace=False)

        anchor_choices = []
        for anchor in anchors:
            low = max(0, int(anchor) - 16)
            high = min(seq_len, int(anchor) + 17)
            anchor_choices.extend(range(low, high))
        anchor_pool = np.array(sorted(set(anchor_choices)), dtype=np.int32)
        anchor_hits = rng.choice(anchor_pool, size=min(anchor_count, anchor_pool.size), replace=False)

        burst_center = int((step * 997 + seed * 17) % seq_len)
        burst_low = max(0, burst_center - 64)
        burst_high = min(seq_len, burst_center + 65)
        burst_pool = np.arange(burst_low, burst_high, dtype=np.int32)
        burst = rng.choice(burst_pool, size=min(burst_count, burst_pool.size), replace=False)

        random_hits = rng.choice(seq_len, size=max(0, random_count), replace=False).astype(np.int32)
        combined = np.unique(np.concatenate([recent, anchor_hits, burst, random_hits]))
        refill_count = topk - combined.size
        if refill_count > 0:
            missing = np.setdiff1d(
                np.arange(seq_len, dtype=np.int32),
                combined,
                assume_unique=False,
            )
            extra = rng.choice(missing, size=refill_count, replace=False).astype(np.int32)
            combined = np.concatenate([combined, extra])
        selected = combined[:topk].astype(np.int32)
        rng.shuffle(selected)
        positions[step] = selected
        rank_weights = np.linspace(1.0, 0.01, topk, dtype=np.float32)
        weights[step] = rank_weights

    return AccessTrace(positions=positions, weights=weights, query_positions=query_positions)
