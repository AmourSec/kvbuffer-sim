from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


DEFAULT_OVERLAP_RATIOS = (0.35, 0.62, 0.76, 0.79, 0.81, 0.83, 0.835, 0.845, 0.859, 0.86)


@dataclass(frozen=True)
class OverlapTargets:
    topk: int
    ratios: tuple[float, ...]
    cumulative_counts: tuple[int, ...]
    age_counts: tuple[int, ...]

    @classmethod
    def from_ratios(cls, topk: int, ratios: tuple[float, ...]) -> "OverlapTargets":
        if topk <= 0 or not ratios:
            raise ValueError("topk and ratios must be non-empty and positive")
        if any(value < 0.0 or value > 1.0 for value in ratios):
            raise ValueError("overlap ratios must be within [0, 1]")
        if any(right < left for left, right in zip(ratios, ratios[1:])):
            raise ValueError("overlap ratios must be non-decreasing")
        cumulative = tuple(int(round(topk * value)) for value in ratios)
        exact_ages = (cumulative[0],) + tuple(
            cumulative[index] - cumulative[index - 1] for index in range(1, len(cumulative))
        )
        cold = topk - cumulative[-1]
        return cls(topk, ratios, cumulative, exact_ages + (cold,))


@dataclass(frozen=True)
class OverlapTrace:
    positions: np.ndarray
    scores: np.ndarray
    reuse_age: np.ndarray
    query_positions: np.ndarray
    history_positions: np.ndarray
    history_query_positions: np.ndarray


def _stable_uniform(seed: int, step: int, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint64)
    with np.errstate(over="ignore"):
        payload = (
            values * np.uint64(0x9E3779B185EBCA87)
            + np.uint64(seed) * np.uint64(0xD1B54A32D192ED03)
            + np.uint64(step + 1) * np.uint64(0x94D049BB133111EB)
        )
        payload ^= payload >> np.uint64(30)
        payload *= np.uint64(0xBF58476D1CE4E5B9)
        payload ^= payload >> np.uint64(27)
        payload *= np.uint64(0x94D049BB133111EB)
        payload ^= payload >> np.uint64(31)
    return ((payload >> np.uint64(11)).astype(np.float64) / float(1 << 53)).astype(np.float32)


def _candidate_scores(
    positions: np.ndarray,
    query: int,
    step: int,
    seed: int,
    token_ids: np.ndarray,
    segment_ids: np.ndarray,
    *,
    segment_count: int | None = None,
    static_scores: np.ndarray | None = None,
    phase_scores: np.ndarray | None = None,
) -> np.ndarray:
    if static_scores is None:
        static_keys = (
            positions.astype(np.uint64)
            ^ (token_ids[positions].astype(np.uint64) << np.uint64(32))
        )
        static_u = np.maximum(_stable_uniform(seed, -1, static_keys), np.float32(1e-7))
        static = np.minimum(-np.log(static_u), np.float32(8.0))
    else:
        static = static_scores[positions]
    if segment_count is None:
        segment_count = max(1, int(segment_ids.max()) + 1)
    active_segment = (max(0, step) // 64) % segment_count
    if phase_scores is None:
        phase = np.exp(
            -np.abs(segment_ids[positions] - active_segment) / np.float32(4.0)
        )
    else:
        phase = phase_scores[positions]
    distance = query - positions
    recency = 1.0 - np.log1p(distance) / np.log1p(np.float32(query))
    jitter = _stable_uniform(seed, step, positions) * 2.0 - 1.0
    return (
        static
        + np.float32(1.5) * phase
        + np.float32(0.25) * recency
        + np.float32(0.01) * jitter
    ).astype(np.float32)


def _select_scored(
    candidates: np.ndarray,
    scores: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if count == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if candidates.size < count:
        raise ValueError(f"age bucket has {candidates.size} candidates but needs {count}")

    if candidates.size == count:
        chosen_indices = np.arange(count)
    else:
        boundary_score = np.partition(scores, -count)[-count]
        better_indices = np.flatnonzero(scores > boundary_score)
        tied_indices = np.flatnonzero(scores == boundary_score)
        tied_needed = count - better_indices.size
        if tied_indices.size > tied_needed:
            tied_order = np.argsort(candidates[tied_indices], kind="stable")
            tied_indices = tied_indices[tied_order[:tied_needed]]
        chosen_indices = np.concatenate([better_indices, tied_indices])

    chosen = candidates[chosen_indices].astype(np.int32, copy=False)
    chosen_scores = scores[chosen_indices].astype(np.float32, copy=False)
    order = np.lexsort((chosen, -chosen_scores))
    return chosen[order], chosen_scores[order]


def _take_best(
    candidates: np.ndarray,
    count: int,
    score_fn,
) -> tuple[np.ndarray, np.ndarray]:
    if count == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if candidates.size < count:
        raise ValueError(f"age bucket has {candidates.size} candidates but needs {count}")
    scores = score_fn(candidates)
    return _select_scored(candidates, scores, count)


def _take_best_cold(
    all_positions: np.ndarray,
    query: int,
    last_seen: np.ndarray,
    cutoff: int,
    count: int,
    score_fn,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    best_positions = np.empty(0, dtype=np.int32)
    best_scores = np.empty(0, dtype=np.float32)
    eligible_count = 0

    for start in range(0, query, chunk_size):
        stop = min(query, start + chunk_size)
        chunk_positions = all_positions[start:stop]
        candidates = chunk_positions[last_seen[start:stop] < cutoff]
        if candidates.size == 0:
            continue
        eligible_count += candidates.size
        candidate_scores = score_fn(candidates)
        merged_positions = np.concatenate([best_positions, candidates])
        merged_scores = np.concatenate([best_scores, candidate_scores])
        keep = min(count, merged_positions.size)
        best_positions, best_scores = _select_scored(
            merged_positions,
            merged_scores,
            keep,
        )

    if eligible_count < count:
        raise ValueError(f"age bucket has {eligible_count} candidates but needs {count}")
    return best_positions, best_scores


def generate_overlap_trace(
    tokens: np.ndarray,
    segment_ids: np.ndarray,
    topk: int,
    decode_steps: int,
    history_steps: int,
    first_query_position: int,
    targets: OverlapTargets,
    seed: int,
) -> OverlapTrace:
    tokens = np.asarray(tokens)
    segment_ids = np.asarray(segment_ids)
    if tokens.ndim != 1 or segment_ids.ndim != 1 or tokens.shape != segment_ids.shape:
        raise ValueError("tokens and segment_ids must be one-dimensional arrays with matching shapes")
    if topk <= 0 or decode_steps <= 0:
        raise ValueError("topk and decode_steps must be positive")
    if history_steps != len(targets.ratios):
        raise ValueError("history_steps must equal the number of target ratios")
    if targets.topk != topk or len(targets.age_counts) != history_steps + 1:
        raise ValueError("targets must match topk and history_steps")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    first_history_query = first_query_position - history_steps
    if first_history_query < topk or first_query_position + decode_steps > tokens.size:
        raise ValueError("query positions must allow causal topk selection within the input arrays")

    history_positions = np.empty((history_steps, topk), dtype=np.int32)
    history_query_positions = np.arange(
        first_history_query, first_query_position, dtype=np.int32
    )
    positions = np.empty((decode_steps, topk), dtype=np.int32)
    scores = np.empty((decode_steps, topk), dtype=np.float32)
    reuse_age = np.empty((decode_steps, topk), dtype=np.int8)
    query_positions = np.arange(
        first_query_position, first_query_position + decode_steps, dtype=np.int32
    )
    last_seen = np.full(tokens.size, np.iinfo(np.int32).min, dtype=np.int32)
    rows: deque[np.ndarray] = deque(maxlen=history_steps)
    segment_count = max(1, int(segment_ids.max()) + 1)
    all_positions = np.arange(tokens.size, dtype=np.int32)
    static_keys = (
        all_positions.astype(np.uint64)
        ^ (tokens.astype(np.uint64) << np.uint64(32))
    )
    static_u = np.maximum(_stable_uniform(seed, -1, static_keys), np.float32(1e-7))
    static_scores = np.minimum(-np.log(static_u), np.float32(8.0))
    active_segment = -1
    phase_scores: np.ndarray | None = None

    for step in range(history_steps + decode_steps):
        is_history = step < history_steps
        query = int(first_history_query + step)
        bucket_positions: list[np.ndarray] = []
        bucket_scores: list[np.ndarray] = []
        cold_count = targets.age_counts[-1]

        next_active_segment = (max(0, step) // 64) % segment_count
        if next_active_segment != active_segment:
            active_segment = next_active_segment
            phase_scores = np.exp(
                -np.abs(segment_ids - active_segment) / np.float32(4.0)
            )

        score_fn = lambda candidates: _candidate_scores(
            candidates,
            query,
            step,
            seed,
            tokens,
            segment_ids,
            segment_count=segment_count,
            static_scores=static_scores,
            phase_scores=phase_scores,
        )
        for age, count in enumerate(targets.age_counts[:-1], start=1):
            if age > len(rows):
                cold_count += count
                continue
            candidates = rows[-age]
            candidates = candidates[last_seen[candidates] == step - age]
            selected, selected_scores = _take_best(candidates, count, score_fn)
            bucket_positions.append(selected)
            bucket_scores.append(selected_scores)

        selected, selected_scores = _take_best_cold(
            all_positions,
            query,
            last_seen,
            step - history_steps,
            cold_count,
            score_fn,
        )
        bucket_positions.append(selected)
        bucket_scores.append(selected_scores)

        selected = np.concatenate(bucket_positions)
        selected_scores = np.concatenate(bucket_scores)
        order = np.lexsort((selected, -selected_scores))
        selected = selected[order]
        selected_scores = selected_scores[order]

        if is_history:
            history_positions[step] = selected
            row = history_positions[step]
        else:
            row_index = step - history_steps
            previous_seen = last_seen[selected]
            reuse_age[row_index] = np.where(
                previous_seen < step - history_steps,
                0,
                step - previous_seen,
            ).astype(np.int8)
            positions[row_index] = selected
            scores[row_index] = selected_scores
            row = positions[row_index]
        last_seen[selected] = step
        rows.append(row)

    return OverlapTrace(
        positions=positions,
        scores=scores,
        reuse_age=reuse_age,
        query_positions=query_positions,
        history_positions=history_positions,
        history_query_positions=history_query_positions,
    )
