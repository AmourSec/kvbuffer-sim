import numpy as np
import pytest

import kvbuffer.policies as policies_module
from kvbuffer.policies import (
    FifoPolicy,
    LfuPolicy,
    LruPolicy,
    OracleNextUsePolicy,
    RandomPolicy,
    create_policy,
)


def test_lru_evicts_least_recently_used_position():
    policy = LruPolicy()
    buffer = {1, 2, 3}
    policy.on_load(1, step=0)
    policy.on_load(2, step=1)
    policy.on_load(3, step=2)
    policy.on_access(2, step=3, hit=True)

    assert policy.evict(buffer, step=4) == 1


def test_lru_victim_selection_does_not_iterate_candidate_set():
    class MembershipOnlyCandidates(set):
        def __iter__(self):
            raise AssertionError("LRU must not scan the candidate set")

    policy = LruPolicy()
    policy.on_load(1, step=0)
    policy.on_load(2, step=1)
    policy.on_load(3, step=2)

    candidates = MembershipOnlyCandidates({2, 3})
    assert policy.evict(candidates, step=3) == 2


def test_lfu_evicts_lowest_frequency_with_lru_tie_break():
    policy = LfuPolicy()
    buffer = {1, 2, 3}
    for position in buffer:
        policy.on_load(position, step=position)
    policy.on_access(1, step=4, hit=True)
    policy.on_access(1, step=5, hit=True)
    policy.on_access(2, step=6, hit=True)

    assert policy.evict(buffer, step=7) == 3


def test_lfu_miss_lifecycle_counts_load_once():
    policy = LfuPolicy()
    policy.on_load(1, step=0)
    policy.on_access(1, step=0, hit=False)
    policy.on_load(2, step=1)
    policy.on_access(1, step=2, hit=True)

    assert policy.evict({1, 2}, step=3) == 2


def test_lfu_miss_access_does_not_increase_frequency():
    policy = LfuPolicy()
    policy.on_load(1, step=0)
    policy.on_access(1, step=0, hit=False)
    policy.on_load(2, step=1)

    assert policy.evict({1, 2}, step=2) == 1


@pytest.mark.parametrize(
    "policy",
    [
        LfuPolicy(),
        FifoPolicy(),
        RandomPolicy(seed=11),
        OracleNextUsePolicy(trace_positions=[]),
    ],
    ids=("lfu", "fifo", "random", "oracle"),
)
def test_batch_candidate_index_iterates_eligible_set_once(policy):
    class IterationCountingSet(set):
        iteration_count = 0

        def __iter__(self):
            self.iteration_count += 1
            return super().__iter__()

    residents = set(range(64))
    for position in residents:
        policy.on_load(position, step=position)
    candidates = IterationCountingSet(residents)

    policy.begin_batch(
        residents,
        candidates,
        step=len(residents),
    )
    try:
        for step in range(32):
            victim = policy.evict(
                residents,
                step=len(residents) + step,
                eligible_candidates=candidates,
            )
            candidates.remove(victim)
            residents.remove(victim)
            policy.on_evict(victim, step=len(residents) + step)
    finally:
        policy.end_batch()

    assert candidates.iteration_count == 1


def test_oracle_batch_eviction_does_not_pop_resident_priority_heap(
    monkeypatch,
):
    policy = OracleNextUsePolicy(trace_positions=[])
    residents = set(range(64))
    for position in residents:
        policy.on_load(position, step=position)
    candidates = set(range(32, 64))
    resident_heap = policy.heap
    resident_heap_pops = 0
    original_heappop = policies_module.heapq.heappop

    def count_resident_heap_pops(heap):
        nonlocal resident_heap_pops
        if heap is resident_heap:
            resident_heap_pops += 1
        return original_heappop(heap)

    monkeypatch.setattr(
        policies_module.heapq,
        "heappop",
        count_resident_heap_pops,
    )

    policy.begin_batch(residents, candidates, step=64)
    try:
        for step in range(32):
            victim = policy.evict(
                residents,
                step=64 + step,
                eligible_candidates=candidates,
            )
            candidates.remove(victim)
            residents.remove(victim)
            policy.on_evict(victim, step=64 + step)
    finally:
        policy.end_batch()

    assert resident_heap_pops == 0


@pytest.mark.parametrize("policy", [LruPolicy(), LfuPolicy()])
def test_hit_only_policy_metadata_stays_bounded_by_resident_state(policy):
    residents = set(range(64))
    for position in residents:
        policy.on_load(position, step=position)

    for request_index in range(1_000_000):
        position = request_index % len(residents)
        policy.on_access(
            position,
            step=len(residents) + request_index,
            hit=True,
        )

    metadata_entries = sum(
        len(value)
        for value in vars(policy).values()
        if isinstance(value, (dict, list, set))
    )
    assert metadata_entries <= 2 * len(residents)
    assert policy.evict(residents, step=1_000_064) in residents


def test_fifo_evicts_oldest_loaded_position():
    policy = FifoPolicy()
    buffer = {10, 20}
    policy.on_load(10, step=5)
    policy.on_load(20, step=6)

    assert policy.evict(buffer, step=7) == 10


def test_fifo_preserves_pinned_metadata_for_later_eviction():
    policy = FifoPolicy()
    for step, position in enumerate((0, 1, 2)):
        policy.on_load(position, step=step)

    assert policy.evict({2}, step=3) == 2
    policy.on_evict(2, step=3)
    policy.on_load(3, step=3)

    assert policy.evict({0, 1, 3}, step=4) == 0


def test_random_policy_is_seeded():
    first = RandomPolicy(seed=11)
    second = RandomPolicy(seed=11)
    buffer = {1, 2, 3, 4}

    assert first.evict(buffer, step=0) == second.evict(buffer, step=0)


def test_random_policy_preserves_pinned_resident_metadata():
    policy = RandomPolicy(seed=1)
    residents = {0, 1, 2}
    for step, position in enumerate(sorted(residents)):
        policy.on_load(position, step=step)

    victim = policy.evict(
        residents,
        step=3,
        eligible_candidates={2},
    )

    assert victim == 2
    assert set(policy.positions) == residents
    assert set(policy.indices) == residents


def test_oracle_evicts_position_used_farthest_in_future():
    trace = [[1, 2], [1], [3], [2]]
    policy = OracleNextUsePolicy(trace_positions=trace)
    buffer = {1, 2, 3}
    for position in buffer:
        policy.on_load(position, step=0)

    assert policy.evict(buffer, step=0) == 3


def test_oracle_policy_preserves_pinned_valid_heap_entries():
    trace = [[0, 1, 2], [0, 3, 1], [2, 3, 4]]
    policy = OracleNextUsePolicy(trace_positions=trace)
    residents = {0, 1, 2}
    for step, position in enumerate(trace[0]):
        policy.on_load(position, step=step)
        policy.on_access(position, step=step, hit=False)

    policy.on_access(0, step=3, hit=True)
    victim = policy.evict(
        residents,
        step=4,
        eligible_candidates={2},
    )

    valid_heap_positions = {
        position
        for negative_next_use, position in policy.heap
        if policy.next_use.get(position) == -negative_next_use
    }
    assert victim == 2
    assert {0, 1} <= valid_heap_positions


def test_oracle_legacy_subset_evict_preserves_unlisted_metadata():
    trace = [[0, 1, 2], [0, 3, 1], [2, 3, 4]]
    policy = OracleNextUsePolicy(trace_positions=trace)
    for step, position in enumerate(trace[0]):
        policy.on_load(position, step=step)
        policy.on_access(position, step=step, hit=False)

    policy.on_access(0, step=3, hit=True)
    assert policy.evict({2}, step=4) == 2

    valid_heap_positions = {
        position
        for negative_next_use, position in policy.heap
        if policy.next_use.get(position) == -negative_next_use
    }
    assert {0, 1} <= valid_heap_positions


def test_oracle_future_occurrences_use_packed_numpy_arrays():
    trace = np.array(
        [[2, 1, 2], [3, 1, 2]],
        dtype=np.int32,
    )

    policy = OracleNextUsePolicy(trace_positions=trace)

    assert not hasattr(policy, "future_indices")
    assert policy.future_offsets.dtype == np.int64
    assert policy.future_request_indices.dtype == np.uint32
    np.testing.assert_array_equal(
        policy.future_offsets,
        np.array([0, 0, 2, 5, 6], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        policy.future_request_indices,
        np.array([1, 4, 0, 2, 5, 3], dtype=np.uint32),
    )


def test_oracle_flatten_preserves_integer_ndarray_storage():
    trace = np.arange(12, dtype=np.int32).reshape(3, 4)

    flattened = OracleNextUsePolicy._flatten_trace_positions(trace)

    assert flattened.dtype == trace.dtype
    assert np.shares_memory(flattened, trace)


def test_oracle_priority_metadata_stays_bounded_for_one_million_hits():
    policy = OracleNextUsePolicy(
        trace_positions=np.zeros((1, 1), dtype=np.int32)
    )
    policy.on_load(0, step=0)

    for step in range(1_000_000):
        policy.on_access(0, step=step, hit=True)

    assert len(policy.next_use) == 1
    assert len(policy.heap) <= policy.priority_heap_limit
    assert policy.priority_heap_limit <= 64


def test_policy_factory_rejects_unknown_policy():
    try:
        create_policy("missing", seed=1, trace_positions=[])
    except ValueError as exc:
        assert "unknown policy" in str(exc)
    else:
        raise AssertionError("expected ValueError")


@pytest.mark.parametrize("policy", [LruPolicy(), LfuPolicy(), FifoPolicy()])
def test_stateful_policies_reject_eviction_with_missing_state(policy):
    with pytest.raises(RuntimeError, match="missing policy state"):
        policy.evict({1}, step=0)
