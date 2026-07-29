from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .overlap_trace import OverlapTargets, OverlapTrace


_ERROR_COUNT_KEYS = (
    "shape_error_count",
    "dtype_error_count",
    "query_discontinuity_count",
    "query_out_of_range_count",
    "duplicate_count",
    "causal_violation_count",
    "out_of_range_count",
    "non_finite_score_count",
    "score_order_violation_count",
    "reuse_age_mismatch_count",
    "reuse_age_unverifiable_count",
    "age_quota_mismatch_count",
    "window_mismatch_count",
)
DEFAULT_MAX_ERROR_SAMPLES = 100


def _is_array_with_shape(value: Any, shape: tuple[int, ...]) -> bool:
    return isinstance(value, np.ndarray) and value.shape == shape


def _count_summary(target_count: int, counts: list[int], failing_rows: list[int]) -> dict[str, Any]:
    if not counts:
        return {
            "target_count": target_count,
            "mean_count": 0.0,
            "min_count": 0,
            "max_count": 0,
            "max_abs_error": 0,
            "samples": 0,
            "failing_rows": 0,
            "first_failing_rows": [],
        }

    values = np.asarray(counts, dtype=np.int64)
    return {
        "target_count": target_count,
        "mean_count": float(values.mean()),
        "min_count": int(values.min()),
        "max_count": int(values.max()),
        "max_abs_error": int(np.abs(values - target_count).max()),
        "samples": len(counts),
        "failing_rows": len(failing_rows),
        "first_failing_rows": failing_rows[:10],
    }


def analyze_overlap_trace(
    trace: OverlapTrace,
    targets: OverlapTargets,
    seq_len: int,
    *,
    max_error_samples: int = DEFAULT_MAX_ERROR_SAMPLES,
) -> dict[str, Any]:
    """Independently validate an overlap trace from its persisted arrays."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if type(max_error_samples) is not int or max_error_samples < 0:
        raise ValueError("max_error_samples must be a non-negative integer")

    positions = trace.positions
    rows = int(positions.shape[0]) if isinstance(positions, np.ndarray) and positions.ndim == 2 else 0
    topk = int(positions.shape[1]) if isinstance(positions, np.ndarray) and positions.ndim == 2 else 0
    history_steps = len(targets.ratios)
    expected_position_shape = (rows, targets.topk)
    expected_history_shape = (history_steps, targets.topk)

    report: dict[str, Any] = {
        "ok": False,
        "rows": rows,
        "topk": topk,
        "duplicate_count": 0,
        "causal_violation_count": 0,
        "out_of_range_count": 0,
        "reuse_age_mismatch_count": 0,
        "shape_error_count": 0,
        "dtype_error_count": 0,
        "query_discontinuity_count": 0,
        "query_out_of_range_count": 0,
        "score_order_violation_count": 0,
        "non_finite_score_count": 0,
        "age_quota_mismatch_count": 0,
        "window_mismatch_count": 0,
        "reuse_age_unverifiable_count": 0,
        "unique_positions": 0,
        "windows": [],
        "age_quotas": [],
        "error_sample_limit": max_error_samples,
        "errors_truncated": False,
        "errors_omitted_count": 0,
        "errors": [],
    }

    def add_error(
        kind: str,
        *,
        row: int | None,
        window: int | None,
        expected: Any,
        actual: Any,
        field: str | None = None,
        column: int | None = None,
    ) -> None:
        if len(report["errors"]) >= max_error_samples:
            report["errors_truncated"] = True
            report["errors_omitted_count"] += 1
            return
        report["errors"].append(
            {
                "kind": kind,
                "row": row,
                "window": window,
                "expected": expected,
                "actual": actual,
                "field": field,
                "column": column,
            }
        )

    def add_indexed_errors(
        indexes: np.ndarray,
        emit: Callable[[Any], None],
    ) -> None:
        count = int(indexes.size)
        remaining = max_error_samples - len(report["errors"])
        sampled = min(count, max(remaining, 0))
        for index in indexes[:sampled]:
            emit(index)
        omitted = count - sampled
        if omitted:
            report["errors_truncated"] = True
            report["errors_omitted_count"] += omitted

    arrays = (
        ("positions", positions, expected_position_shape, np.dtype(np.int32)),
        ("scores", trace.scores, expected_position_shape, np.dtype(np.float32)),
        ("reuse_age", trace.reuse_age, expected_position_shape, np.dtype(np.int8)),
        ("query_positions", trace.query_positions, (rows,), np.dtype(np.int32)),
        ("history_positions", trace.history_positions, expected_history_shape, np.dtype(np.int32)),
        (
            "history_query_positions",
            trace.history_query_positions,
            (history_steps,),
            np.dtype(np.int32),
        ),
    )
    for name, value, expected_shape, expected_dtype in arrays:
        if not isinstance(value, np.ndarray) or value.shape != expected_shape:
            report["shape_error_count"] += 1
            add_error(
                "shape",
                row=None,
                window=None,
                expected=expected_shape,
                actual=getattr(value, "shape", None),
                field=name,
            )
        if not isinstance(value, np.ndarray) or value.dtype != expected_dtype:
            report["dtype_error_count"] += 1
            add_error(
                "dtype",
                row=None,
                window=None,
                expected=str(expected_dtype),
                actual=str(getattr(value, "dtype", None)),
                field=name,
            )

    query_positions_valid = _is_array_with_shape(trace.query_positions, (rows,)) and trace.query_positions.dtype == np.int32
    history_queries_valid = (
        _is_array_with_shape(trace.history_query_positions, (history_steps,))
        and trace.history_query_positions.dtype == np.int32
    )
    if query_positions_valid:
        out_of_bounds = np.flatnonzero(
            (trace.query_positions < 0) | (trace.query_positions >= seq_len)
        )
        for row in out_of_bounds:
            report["query_out_of_range_count"] += 1
            add_error(
                "query_out_of_range",
                row=int(row),
                window=None,
                expected=f"0 <= query < {seq_len}",
                actual=int(trace.query_positions[row]),
                field="query_positions",
            )
        for row in range(1, rows):
            expected_query = int(trace.query_positions[row - 1]) + 1
            actual_query = int(trace.query_positions[row])
            if actual_query == expected_query:
                continue
            report["query_discontinuity_count"] += 1
            add_error(
                "query_continuity",
                row=row,
                window=None,
                expected=expected_query,
                actual=actual_query,
            )
    if history_queries_valid:
        out_of_bounds = np.flatnonzero(
            (trace.history_query_positions < 0)
            | (trace.history_query_positions >= seq_len)
        )
        for index in out_of_bounds:
            report["query_out_of_range_count"] += 1
            add_error(
                "query_out_of_range",
                row=int(index) - history_steps,
                window=None,
                expected=f"0 <= query < {seq_len}",
                actual=int(trace.history_query_positions[index]),
                field="history_query_positions",
            )
        for index in range(1, history_steps):
            expected_query = int(trace.history_query_positions[index - 1]) + 1
            actual_query = int(trace.history_query_positions[index])
            if actual_query == expected_query:
                continue
            report["query_discontinuity_count"] += 1
            add_error(
                "query_continuity",
                row=index - history_steps,
                window=None,
                expected=expected_query,
                actual=actual_query,
            )
    if query_positions_valid and history_queries_valid and rows and history_steps:
        expected_first_query = int(trace.history_query_positions[-1]) + 1
        if int(trace.query_positions[0]) != expected_first_query:
            report["query_discontinuity_count"] += 1
            add_error(
                "query_continuity",
                row=0,
                window=None,
                expected=expected_first_query,
                actual=int(trace.query_positions[0]),
            )

    positions_valid = _is_array_with_shape(positions, expected_position_shape) and positions.dtype == np.int32
    history_valid = (
        _is_array_with_shape(trace.history_positions, expected_history_shape)
        and trace.history_positions.dtype == np.int32
    )
    scores_valid = _is_array_with_shape(trace.scores, expected_position_shape) and trace.scores.dtype == np.float32
    reuse_age_valid = _is_array_with_shape(trace.reuse_age, expected_position_shape) and trace.reuse_age.dtype == np.int8

    if scores_valid:
        for row in range(rows):
            finite = np.isfinite(trace.scores[row])
            non_finite_columns = np.flatnonzero(~finite)
            report["non_finite_score_count"] += int(non_finite_columns.size)
            add_indexed_errors(
                non_finite_columns,
                lambda column: add_error(
                    "non_finite_score",
                    row=row,
                    window=None,
                    expected="finite float32 score",
                    actual=float(trace.scores[row, column]),
                    field="scores",
                    column=int(column),
                ),
            )
            comparable = finite[:-1] & finite[1:]
            inversions = np.flatnonzero(
                comparable & (trace.scores[row, :-1] < trace.scores[row, 1:])
            )
            if inversions.size:
                column = int(inversions[0])
                report["score_order_violation_count"] += 1
                add_error(
                    "score_order",
                    row=row,
                    window=None,
                    expected=f"{float(trace.scores[row, column]):.8g} >= next score",
                    actual=float(trace.scores[row, column + 1]),
                )

    if positions_valid and history_valid and query_positions_valid and history_queries_valid:
        unique_positions: set[int] = set()
        last_seen = np.full(seq_len, -history_steps - 1, dtype=np.int64)

        def inspect_row(row_values: np.ndarray, query: int, row: int) -> np.ndarray:
            unique_count = int(np.unique(row_values).size)
            if unique_count != targets.topk:
                report["duplicate_count"] += targets.topk - unique_count
                add_error(
                    "duplicate",
                    row=row,
                    window=None,
                    expected=targets.topk,
                    actual=unique_count,
                )

            in_range = (row_values >= 0) & (row_values < seq_len)
            out_of_range_values = row_values[~in_range]
            report["out_of_range_count"] += int(out_of_range_values.size)
            add_indexed_errors(
                out_of_range_values,
                lambda position: add_error(
                    "out_of_range",
                    row=row,
                    window=None,
                    expected=f"0 <= position < {seq_len}",
                    actual=int(position),
                ),
            )
            causal_values = row_values[row_values >= query]
            report["causal_violation_count"] += int(causal_values.size)
            add_indexed_errors(
                causal_values,
                lambda position: add_error(
                    "causal",
                    row=row,
                    window=None,
                    expected=f"position < {query}",
                    actual=int(position),
                ),
            )
            unique_positions.update(int(position) for position in row_values[in_range])
            return in_range

        for history_index, history_row in enumerate(trace.history_positions):
            logical_step = history_index - history_steps
            query = int(trace.history_query_positions[history_index])
            in_range = inspect_row(history_row, query, logical_step)
            last_seen[history_row[in_range]] = logical_step

        window_counts = [[] for _ in range(history_steps)]
        window_failures = [[] for _ in range(history_steps)]
        age_counts = [[] for _ in range(history_steps + 1)]
        age_failures = [[] for _ in range(history_steps + 1)]
        for row, row_values in enumerate(positions):
            query = int(trace.query_positions[row])
            in_range = inspect_row(row_values, query, row)
            expected_reuse_age = np.zeros(topk, dtype=np.int8)
            if np.any(in_range):
                valid_columns = np.flatnonzero(in_range)
                valid_values = row_values[valid_columns]
                valid_ages = row - last_seen[valid_values]
                expected_reuse_age[valid_columns] = np.where(
                    (valid_ages >= 1) & (valid_ages <= history_steps), valid_ages, 0
                ).astype(np.int8)

                unique_valid_values = np.unique(valid_values)
                unique_ages = row - last_seen[unique_valid_values]
            else:
                unique_ages = np.empty(0, dtype=np.int64)

            for window, target_count in enumerate(targets.cumulative_counts, start=1):
                actual_count = int(np.count_nonzero((unique_ages >= 1) & (unique_ages <= window)))
                window_counts[window - 1].append(actual_count)
                if actual_count != target_count:
                    window_failures[window - 1].append(row)
                    report["window_mismatch_count"] += 1
                    add_error(
                        "window_count",
                        row=row,
                        window=window,
                        expected=target_count,
                        actual=actual_count,
                    )

            unique_reuse_ages = np.where(
                (unique_ages >= 1) & (unique_ages <= history_steps), unique_ages, 0
            ).astype(np.int8)
            actual_age_counts = np.bincount(unique_reuse_ages, minlength=history_steps + 1)
            for age in range(1, history_steps + 1):
                count = int(actual_age_counts[age])
                target_count = targets.age_counts[age - 1]
                age_counts[age - 1].append(count)
                if count != target_count:
                    age_failures[age - 1].append(row)
                    report["age_quota_mismatch_count"] += 1
                    add_error(
                        "age_quota",
                        row=row,
                        window=age,
                        expected=target_count,
                        actual=count,
                    )
            cold_count = int(actual_age_counts[0])
            cold_target = targets.age_counts[-1]
            age_counts[-1].append(cold_count)
            if cold_count != cold_target:
                age_failures[-1].append(row)
                report["age_quota_mismatch_count"] += 1
                add_error(
                    "age_quota",
                    row=row,
                    window=0,
                    expected=cold_target,
                    actual=cold_count,
                )

            if reuse_age_valid:
                invalid_columns = np.flatnonzero(~in_range)
                report["reuse_age_unverifiable_count"] += int(invalid_columns.size)
                add_indexed_errors(
                    invalid_columns,
                    lambda column: add_error(
                        "reuse_age_unverifiable",
                        row=row,
                        window=None,
                        expected="in-range position",
                        actual=int(row_values[column]),
                        field="positions",
                        column=int(column),
                    ),
                )
                mismatches = np.flatnonzero(in_range & (trace.reuse_age[row] != expected_reuse_age))
                report["reuse_age_mismatch_count"] += int(mismatches.size)
                add_indexed_errors(
                    mismatches,
                    lambda column: add_error(
                        "reuse_age",
                        row=row,
                        window=None,
                        expected=int(expected_reuse_age[column]),
                        actual=int(trace.reuse_age[row, column]),
                        column=int(column),
                    ),
                )
            last_seen[row_values[in_range]] = row

        report["unique_positions"] = len(unique_positions)
        report["windows"] = [
            {"k": window, **_count_summary(target, window_counts[window - 1], window_failures[window - 1])}
            for window, target in enumerate(targets.cumulative_counts, start=1)
        ]
        report["age_quotas"] = [
            {
                "age": age if age <= history_steps else 0,
                **_count_summary(target, age_counts[age - 1], age_failures[age - 1]),
            }
            for age, target in enumerate(targets.age_counts, start=1)
        ]
    else:
        report["windows"] = [
            {"k": window, **_count_summary(target, [], [])}
            for window, target in enumerate(targets.cumulative_counts, start=1)
        ]
        report["age_quotas"] = [
            {
                "age": age if age <= history_steps else 0,
                **_count_summary(target, [], []),
            }
            for age, target in enumerate(targets.age_counts, start=1)
        ]

    report["ok"] = all(report[key] == 0 for key in _ERROR_COUNT_KEYS)
    return report


def assert_valid_overlap_report(report: dict[str, Any]) -> None:
    """Raise a diagnostic error when :func:`analyze_overlap_trace` found violations."""
    invalid_counts = [
        f"{key}={report.get(key)!r}"
        for key in _ERROR_COUNT_KEYS
        if type(report.get(key)) is not int or report.get(key) != 0
    ]
    if report.get("ok") is True and not invalid_counts:
        return

    errors = report.get("errors")
    first_error = errors[0] if isinstance(errors, list) and errors else {}
    raise ValueError(
        "overlap trace validation failed: "
        + ", ".join(invalid_counts)
        + f"; first_error={first_error}"
    )
