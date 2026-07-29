import numpy as np

from kvbuffer.overlap_trace import (
    DEFAULT_OVERLAP_RATIOS,
    OverlapTargets,
    _candidate_scores,
    generate_overlap_trace,
)


def test_default_targets_convert_to_exact_2048_counts():
    targets = OverlapTargets.from_ratios(2048, DEFAULT_OVERLAP_RATIOS)

    assert targets.cumulative_counts == (717, 1270, 1556, 1618, 1659, 1700, 1710, 1731, 1759, 1761)
    assert targets.age_counts == (717, 553, 286, 62, 41, 41, 10, 21, 28, 2, 287)
    assert sum(targets.age_counts) == 2048


def test_every_formal_row_matches_all_overlap_counts_and_is_causal():
    seq_len = 4096
    topk = 100
    decode_steps = 32
    first_query = seq_len - decode_steps
    tokens = np.arange(seq_len, dtype=np.uint32) % 251
    segment_ids = np.arange(seq_len, dtype=np.int32) // 32
    targets = OverlapTargets.from_ratios(topk, DEFAULT_OVERLAP_RATIOS)

    trace = generate_overlap_trace(
        tokens=tokens,
        segment_ids=segment_ids,
        topk=topk,
        decode_steps=decode_steps,
        history_steps=10,
        first_query_position=first_query,
        targets=targets,
        seed=11,
    )

    assert trace.positions.shape == (decode_steps, topk)
    assert trace.history_positions.shape == (10, topk)
    for row, query in zip(trace.positions, trace.query_positions, strict=True):
        assert np.unique(row).size == topk
        assert np.all(row < query)

    combined = np.concatenate([trace.history_positions, trace.positions], axis=0)
    for row_index in range(10, combined.shape[0]):
        current = set(combined[row_index].tolist())
        for window, expected in enumerate(targets.cumulative_counts, start=1):
            previous_union = set().union(
                *(set(combined[row_index - lag].tolist()) for lag in range(1, window + 1))
            )
            assert len(current & previous_union) == expected


def test_cold_bucket_selects_exact_global_topk_from_all_eligible_positions():
    topk = 64
    first_history_query = 8192
    first_query = first_history_query + 10
    tokens = np.arange(first_query + 1, dtype=np.uint32) % 251
    segment_ids = np.arange(first_query + 1, dtype=np.int32) // 16
    targets = OverlapTargets.from_ratios(topk, (0.0,) * 10)
    seed = 23

    trace = generate_overlap_trace(
        tokens=tokens,
        segment_ids=segment_ids,
        topk=topk,
        decode_steps=1,
        history_steps=10,
        first_query_position=first_query,
        targets=targets,
        seed=seed,
    )

    candidates = np.arange(first_history_query, dtype=np.int32)
    candidate_scores = _candidate_scores(
        candidates,
        first_history_query,
        0,
        seed,
        tokens,
        segment_ids,
    )
    expected_order = np.lexsort((candidates, -candidate_scores))
    expected = candidates[expected_order[:topk]]

    np.testing.assert_array_equal(trace.history_positions[0], expected)


def test_reuse_age_matches_reconstructed_last_seen_and_target_counts():
    seq_len = 4096
    topk = 100
    decode_steps = 32
    tokens = np.arange(seq_len, dtype=np.uint32) % 251
    segment_ids = np.arange(seq_len, dtype=np.int32) // 32
    targets = OverlapTargets.from_ratios(topk, DEFAULT_OVERLAP_RATIOS)
    trace = generate_overlap_trace(
        tokens=tokens,
        segment_ids=segment_ids,
        topk=topk,
        decode_steps=decode_steps,
        history_steps=10,
        first_query_position=seq_len - decode_steps,
        targets=targets,
        seed=11,
    )

    combined = np.concatenate([trace.history_positions, trace.positions], axis=0)
    last_seen = np.full(seq_len, np.iinfo(np.int32).min, dtype=np.int32)
    expected_target_counts = np.asarray(targets.age_counts)
    for step, row in enumerate(combined):
        if step >= 10:
            previous_seen = last_seen[row]
            expected = np.where(previous_seen < step - 10, 0, step - previous_seen)
            actual = trace.reuse_age[step - 10]
            np.testing.assert_array_equal(actual, expected)

            bincount = np.bincount(actual, minlength=11)
            counts_in_target_order = np.concatenate([bincount[1:], bincount[:1]])
            np.testing.assert_array_equal(counts_in_target_order, expected_target_counts)
        last_seen[row] = step


def test_overlap_trace_is_deterministic_and_scores_are_descending():
    tokens = np.arange(2048, dtype=np.uint32)
    segments = np.arange(2048, dtype=np.int32) // 16
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    kwargs = dict(
        tokens=tokens,
        segment_ids=segments,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
        seed=19,
    )

    first = generate_overlap_trace(**kwargs)
    second = generate_overlap_trace(**kwargs)

    np.testing.assert_array_equal(first.positions, second.positions)
    np.testing.assert_array_equal(first.reuse_age, second.reuse_age)
    assert np.all(first.scores[:, :-1] >= first.scores[:, 1:])


def test_different_seed_changes_positions_but_not_overlap_quotas():
    tokens = np.arange(2048, dtype=np.uint32)
    segments = np.arange(2048, dtype=np.int32) // 16
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    kwargs = dict(
        tokens=tokens,
        segment_ids=segments,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
    )

    first = generate_overlap_trace(seed=19, **kwargs)
    second = generate_overlap_trace(seed=20, **kwargs)

    assert not np.array_equal(first.positions, second.positions)
    assert np.array_equal(
        np.bincount(first.reuse_age.ravel(), minlength=11),
        np.bincount(second.reuse_age.ravel(), minlength=11),
    )
