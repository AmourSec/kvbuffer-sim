import numpy as np

from kvbuffer.trace import generate_access_trace


def test_trace_shapes_and_ranges_are_valid():
    trace = generate_access_trace(seq_len=4096, topk=128, decode_steps=16, seed=5)

    assert trace.positions.shape == (16, 128)
    assert trace.weights.shape == (16, 128)
    assert trace.query_positions.shape == (16,)
    assert trace.positions.dtype == np.int32
    assert trace.weights.dtype == np.float32
    assert int(trace.positions.min()) >= 0
    assert int(trace.positions.max()) < 4096


def test_trace_is_deterministic_for_same_seed():
    first = generate_access_trace(seq_len=1024, topk=64, decode_steps=8, seed=99)
    second = generate_access_trace(seq_len=1024, topk=64, decode_steps=8, seed=99)

    np.testing.assert_array_equal(first.positions, second.positions)
    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_array_equal(first.query_positions, second.query_positions)


def test_trace_dense_topk_equals_seq_len_covers_all_positions():
    trace = generate_access_trace(seq_len=256, topk=256, decode_steps=2, seed=123)

    assert trace.positions.shape == (2, 256)
    expected = np.arange(256, dtype=np.int32)
    for row in trace.positions:
        np.testing.assert_array_equal(np.sort(row), expected)
