import dataclasses

import numpy as np
import pytest

from kvbuffer.overlap_trace import DEFAULT_OVERLAP_RATIOS, OverlapTargets, generate_overlap_trace
from kvbuffer.validation import analyze_overlap_trace, assert_valid_overlap_report


def make_trace():
    seq_len = 2048
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    trace = generate_overlap_trace(
        tokens=np.arange(seq_len, dtype=np.uint32),
        segment_ids=np.arange(seq_len, dtype=np.int32) // 16,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
        seed=3,
    )
    return trace, targets


def test_validator_recomputes_every_overlap_count():
    trace, targets = make_trace()

    report = analyze_overlap_trace(trace, targets, seq_len=2048)

    assert report["ok"] is True
    assert report["rows"] == 16
    assert report["topk"] == 64
    assert report["duplicate_count"] == 0
    assert report["causal_violation_count"] == 0
    assert report["out_of_range_count"] == 0
    assert report["reuse_age_mismatch_count"] == 0
    assert report["age_quota_mismatch_count"] == 0
    assert all(item["samples"] == report["rows"] for item in report["windows"])
    assert all(item["samples"] == report["rows"] for item in report["age_quotas"])
    assert all(item["failing_rows"] == 0 for item in report["windows"])
    assert all(item["failing_rows"] == 0 for item in report["age_quotas"])


def test_validator_detects_future_position_without_trusting_reuse_age():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    positions[0, 0] = trace.query_positions[0]
    broken = dataclasses.replace(trace, positions=positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["causal_violation_count"] == 1
    assert any(
        error["kind"] == "causal" and error["row"] == 0 and error["actual"] == 2032
        for error in report["errors"]
    )
    with pytest.raises(ValueError, match="overlap trace validation failed"):
        assert_valid_overlap_report(report)


def test_validator_recomputes_overlap_and_age_quotas_from_positions():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    reused_column = int(np.flatnonzero(trace.reuse_age[0] > 0)[0])
    prior = set(trace.history_positions.ravel().tolist())
    current = set(positions[0].tolist())
    cold_position = next(
        position
        for position in range(2032)
        if position not in prior and position not in current
    )
    positions[0, reused_column] = cold_position
    broken = dataclasses.replace(trace, positions=positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["windows"][0]["failing_rows"] >= 1
    assert report["windows"][0]["first_failing_rows"][0] == 0
    assert report["age_quota_mismatch_count"] >= 1
    assert any(
        error["kind"] == "window_count"
        and error["row"] == 0
        and error["window"] == 1
        and error["expected"] == targets.cumulative_counts[0]
        for error in report["errors"]
    )


def test_validator_keeps_invalid_position_rows_in_metrics_and_marks_reuse_age_unverifiable():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    positions[0, 0] = -1
    broken = dataclasses.replace(trace, positions=positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["out_of_range_count"] == 1
    assert report["reuse_age_unverifiable_count"] == 1
    assert all(item["samples"] == report["rows"] for item in report["windows"])
    assert all(item["samples"] == report["rows"] for item in report["age_quotas"])
    assert report["windows"][0]["first_failing_rows"][0] == 0
    assert any(
        error["kind"] == "reuse_age_unverifiable"
        and error["row"] == 0
        and error["column"] == 0
        and error["field"] == "positions"
        for error in report["errors"]
    )


def test_validator_counts_duplicate_row_overlap_from_unique_valid_positions():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    age_one_columns = np.flatnonzero(trace.reuse_age[0] == 1)
    positions[0, age_one_columns[1]] = positions[0, age_one_columns[0]]
    broken = dataclasses.replace(trace, positions=positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["duplicate_count"] == 1
    assert report["windows"][0]["first_failing_rows"][0] == 0
    age_one_quota = next(item for item in report["age_quotas"] if item["age"] == 1)
    assert age_one_quota["first_failing_rows"][0] == 0
    assert any(
        error["kind"] == "window_count"
        and error["row"] == 0
        and error["window"] == 1
        and error["actual"] == targets.cumulative_counts[0] - 1
        for error in report["errors"]
    )


def test_validator_checks_reuse_age_elementwise():
    trace, targets = make_trace()
    reuse_age = np.array(trace.reuse_age, copy=True)
    reuse_age[0, 0] = (reuse_age[0, 0] + 1) % 11
    broken = dataclasses.replace(trace, reuse_age=reuse_age)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["reuse_age_mismatch_count"] == 1
    assert any(
        error["kind"] == "reuse_age"
        and error["row"] == 0
        and error["column"] == 0
        and error["actual"] == reuse_age[0, 0]
        for error in report["errors"]
    )


def test_validator_rejects_out_of_range_history_and_formal_queries():
    trace, targets = make_trace()
    query_positions = np.array(trace.query_positions, copy=True) + 10000
    history_query_positions = np.array(trace.history_query_positions, copy=True) + 10000
    broken = dataclasses.replace(
        trace,
        query_positions=query_positions,
        history_query_positions=history_query_positions,
    )

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["query_out_of_range_count"] == len(query_positions) + len(history_query_positions)
    assert any(
        error["kind"] == "query_out_of_range"
        and error["field"] == "query_positions"
        and error["row"] == 0
        for error in report["errors"]
    )
    assert any(
        error["kind"] == "query_out_of_range"
        and error["field"] == "history_query_positions"
        and error["row"] == -len(history_query_positions)
        for error in report["errors"]
    )
    with pytest.raises(ValueError, match=r"query_out_of_range_count=26"):
        assert_valid_overlap_report(report)


def test_validator_reports_local_query_continuity_breaks_at_formal_boundary():
    trace, targets = make_trace()
    query_positions = np.array(trace.query_positions, copy=True)
    query_positions[0] += 1
    broken = dataclasses.replace(trace, query_positions=query_positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["query_discontinuity_count"] == 2
    assert sorted(
        (error["row"], error["expected"], error["actual"])
        for error in report["errors"]
        if error["kind"] == "query_continuity"
    ) == [(0, 2032, 2033), (1, 2034, 2033)]


@pytest.mark.parametrize(
    "invalid_score",
    [np.nan, np.inf, -np.inf],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_validator_rejects_non_finite_scores_with_element_diagnostics(invalid_score):
    trace, targets = make_trace()
    scores = np.array(trace.scores, copy=True)
    scores[0, 0] = invalid_score
    broken = dataclasses.replace(trace, scores=scores)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["non_finite_score_count"] == 1
    assert any(
        error["kind"] == "non_finite_score"
        and error["row"] == 0
        and error["column"] == 0
        for error in report["errors"]
    )
    with pytest.raises(ValueError, match=r"non_finite_score_count=1"):
        assert_valid_overlap_report(report)


def test_validator_reports_structural_and_row_level_corruption():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    positions[0, 1] = positions[0, 0]
    positions[1, 0] = 2048
    query_positions = np.array(trace.query_positions, copy=True)
    query_positions[2] += 1
    scores = np.array(trace.scores, copy=True)
    scores[3, 0], scores[3, 1] = scores[3, 1], scores[3, 0]
    broken = dataclasses.replace(
        trace,
        positions=positions,
        query_positions=query_positions,
        scores=scores,
    )

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["duplicate_count"] == 1
    assert report["out_of_range_count"] == 1
    assert report["query_discontinuity_count"] == 2
    assert report["score_order_violation_count"] == 1
    assert {error["kind"] for error in report["errors"]} >= {
        "duplicate",
        "out_of_range",
        "query_continuity",
        "score_order",
    }


def test_validator_reports_shape_and_dtype_errors():
    trace, targets = make_trace()
    broken = dataclasses.replace(
        trace,
        positions=trace.positions.astype(np.int64),
        history_positions=trace.history_positions[:-1],
    )

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["dtype_error_count"] == 1
    assert report["shape_error_count"] == 1
    assert {error["kind"] for error in report["errors"]} >= {"dtype", "shape"}
    assert any(
        error["kind"] == "dtype" and error["field"] == "positions"
        for error in report["errors"]
    )
    assert any(
        error["kind"] == "shape" and error["field"] == "history_positions"
        for error in report["errors"]
    )


def test_validator_bounds_diagnostics_for_formal_shape_dense_corruption():
    rows = 4096
    topk = 2048
    history_steps = 10
    seq_len = 131_072
    targets = OverlapTargets.from_ratios(topk, DEFAULT_OVERLAP_RATIOS)
    row = np.arange(topk, dtype=np.int32)
    scores = np.arange(topk, 0, -1, dtype=np.float32)
    trace, _ = make_trace()
    formal_trace = dataclasses.replace(
        trace,
        positions=np.broadcast_to(row, (rows, topk)),
        scores=np.broadcast_to(scores, (rows, topk)),
        reuse_age=np.broadcast_to(
            np.full(topk, 2, dtype=np.int8),
            (rows, topk),
        ),
        query_positions=np.arange(65_536, 65_536 + rows, dtype=np.int32),
        history_positions=np.broadcast_to(row, (history_steps, topk)),
        history_query_positions=np.arange(
            65_536 - history_steps,
            65_536,
            dtype=np.int32,
        ),
    )

    report = analyze_overlap_trace(
        formal_trace,
        targets,
        seq_len=seq_len,
        max_error_samples=64,
    )

    assert report["ok"] is False
    assert report["reuse_age_mismatch_count"] == rows * topk
    assert report["error_sample_limit"] == 64
    assert len(report["errors"]) == 64
    assert report["errors_truncated"] is True
    assert report["errors_omitted_count"] >= rows * topk - 64
