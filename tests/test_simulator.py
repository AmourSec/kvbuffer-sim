import numpy as np
import pytest

import kvbuffer.simulator as simulator_module
from kvbuffer.backends.base import BatchResult
from kvbuffer.backends.cpu import CpuKvBuffer
from kvbuffer.config import SimulatorCosts
from kvbuffer.policies import LfuPolicy
from kvbuffer.simulator import simulate_trace, simulate_trace_with_backend


POLICY_NAMES = ("lru", "lfu", "fifo", "random", "oracle_next_use")


def test_simulator_counts_hits_misses_evictions_and_bytes():
    positions = np.array(
        [
            [1, 2],
            [2, 3],
            [1, 3],
        ],
        dtype=np.int32,
    )

    metrics = simulate_trace(
        positions=positions,
        buffer_size=2,
        policy_name="lru",
        kv_bytes_per_token=16,
        seed=1,
        costs=SimulatorCosts(hit_cost=1.0, ddr_load_cost=10.0, eviction_cost=2.0),
    )

    assert metrics["total_requests"] == 6
    assert metrics["hits"] == 2
    assert metrics["misses"] == 4
    assert metrics["ddr_loads"] == metrics["misses"]
    assert metrics["evictions"] == 2
    assert metrics["estimated_ddr_bytes"] == 64
    assert metrics["hit_rate"] == 2 / 6
    assert metrics["misses_per_step_p50"] >= 0


def test_oracle_policy_runs_on_trace():
    positions = np.array([[1, 2], [1, 3], [2, 3]], dtype=np.int32)

    metrics = simulate_trace(
        positions=positions,
        buffer_size=2,
        policy_name="oracle_next_use",
        kv_bytes_per_token=8,
        seed=1,
    )

    assert metrics["total_requests"] == 6
    assert metrics["misses"] <= 4


def test_oracle_uses_per_request_order_within_rows():
    positions = np.array([[4, 2, 3], [2, 2, 2]], dtype=np.int32)
    metrics = simulate_trace(
        positions=positions,
        buffer_size=3,
        policy_name="oracle_next_use",
        kv_bytes_per_token=8,
        seed=1,
    )

    assert metrics["misses"] == 3
    assert metrics["hits"] == 3
    assert metrics["evictions"] == 0


def test_lru_simulator_handles_miss_heavy_trace_at_scale():
    positions = np.arange(2048, dtype=np.int32).reshape(128, 16)

    metrics = simulate_trace(
        positions=positions,
        buffer_size=64,
        policy_name="lru",
        kv_bytes_per_token=8,
        seed=1,
    )

    assert metrics["total_requests"] == 2048
    assert metrics["misses"] == 2048
    assert metrics["evictions"] == 1984


def test_backend_simulator_uses_real_backend_slot_loading():
    positions = np.array([[1, 2], [2, 3], [1, 3]], dtype=np.int32)
    kv_cache = np.arange(4 * 4, dtype=np.float16).reshape(4, 4)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=2, policy_name="lru", seed=1)

    metrics = simulate_trace_with_backend(
        positions=positions,
        backend=backend,
        kv_bytes_per_token=8,
        costs=SimulatorCosts(hit_cost=1.0, ddr_load_cost=10.0, eviction_cost=2.0),
    )

    assert metrics["total_requests"] == 6
    assert metrics["hits"] == 2
    assert metrics["misses"] == 4
    assert metrics["evictions"] == 2
    assert backend.kv_slots.shape == (2, 4)
    assert 3 in backend.position_to_slot


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_fast_metrics_match_cpu_backend_batch_pinning(policy_name):
    positions = np.array(
        [[0, 1, 2], [0, 3, 1], [2, 3, 4]],
        dtype=np.int32,
    )
    kv_cache = np.arange(5 * 2, dtype=np.float16).reshape(5, 2)
    fast_metrics = simulate_trace(
        positions=positions,
        buffer_size=3,
        policy_name=policy_name,
        kv_bytes_per_token=4,
        seed=7,
    )
    backend = CpuKvBuffer(
        kv_cache=kv_cache,
        buffer_size=3,
        policy_name=policy_name,
        seed=7,
        trace_positions=positions.tolist(),
    )

    backend_metrics = simulate_trace_with_backend(
        positions=positions,
        backend=backend,
        kv_bytes_per_token=4,
    )

    assert fast_metrics == backend_metrics


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_fast_metrics_reject_oversized_unique_batch(policy_name):
    positions = np.array([[0, 1, 2]], dtype=np.int32)

    with pytest.raises(ValueError, match="unique positions.*buffer capacity"):
        simulate_trace(
            positions=positions,
            buffer_size=2,
            policy_name=policy_name,
            kv_bytes_per_token=4,
            seed=7,
        )


def test_oracle_fast_metrics_pass_numpy_trace_without_python_list_graph(
    monkeypatch,
):
    positions = np.array([[0, 1], [1, 2]], dtype=np.int32)
    real_create_policy = simulator_module.create_policy
    captured = {}

    def capture_trace(name, seed, trace_positions):
        captured["trace_positions"] = trace_positions
        return real_create_policy(name, seed, trace_positions)

    monkeypatch.setattr(
        simulator_module,
        "create_policy",
        capture_trace,
    )

    simulate_trace(
        positions=positions,
        buffer_size=2,
        policy_name="oracle_next_use",
        kv_bytes_per_token=4,
        seed=7,
    )

    assert captured["trace_positions"] is positions


def test_fast_metrics_starts_one_policy_candidate_index_per_row(monkeypatch):
    class RecordingLfuPolicy(LfuPolicy):
        def __init__(self):
            super().__init__()
            self.begin_calls = 0

        def begin_batch(self, residents, eligible_candidates, *, step):
            self.begin_calls += 1
            return super().begin_batch(
                residents,
                eligible_candidates,
                step=step,
            )

    policy = RecordingLfuPolicy()
    monkeypatch.setattr(
        simulator_module,
        "create_policy",
        lambda *args, **kwargs: policy,
    )
    positions = np.array(
        [[0, 1, 2], [3, 4, 5], [0, 2, 4]],
        dtype=np.int32,
    )

    simulate_trace(
        positions=positions,
        buffer_size=3,
        policy_name="lfu",
        kv_bytes_per_token=4,
        seed=7,
    )

    assert policy.begin_calls == positions.shape[0]


def test_backend_simulator_allows_backend_to_prepare_device_positions():
    class RecordingBackend:
        def __init__(self):
            self.hits = 0
            self.misses = 0
            self.evictions = 0
            self.misses_per_step = []
            self.unique_requested = set()
            self.position_to_slot = {}
            self.kv_slots = np.empty((1, 1), dtype=np.float16)
            self.prepared_rows = []
            self.received_rows = []

        def prepare_positions(self, positions):
            prepared = ("prepared", tuple(int(item) for item in positions))
            self.prepared_rows.append(prepared)
            return prepared

        def ensure_on_device(self, positions):
            self.received_rows.append(positions)
            _, row = positions
            self.misses += len(row)
            self.misses_per_step.append(len(row))
            self.unique_requested.update(row)
            return BatchResult(
                slot_indices=np.arange(len(row), dtype=np.int64),
                topk_kv=np.empty((len(row), 1), dtype=np.float16),
                hits=0,
                misses=len(row),
                evictions=0,
                step_misses=len(row),
                device="test",
            )

    positions = np.array([[1, 2], [3, 4]], dtype=np.int32)
    backend = RecordingBackend()

    metrics = simulate_trace_with_backend(
        positions=positions,
        backend=backend,
        kv_bytes_per_token=2,
    )

    assert backend.prepared_rows == [
        ("prepared", (1, 2)),
        ("prepared", (3, 4)),
    ]
    assert backend.received_rows == backend.prepared_rows
    assert metrics["misses"] == 4
