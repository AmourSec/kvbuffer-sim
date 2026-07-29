import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from kvbuffer.backends.cpu import CpuKvBuffer
from kvbuffer.backends.torch_npu import TorchNpuKvBuffer, _torch_dtype_for


POLICY_NAMES = ("lru", "lfu", "fifo", "random", "oracle_next_use")


class FakeDeviceTensor:
    def __init__(self, array, *, dtype=None, device="cpu"):
        self.array = np.asarray(array)
        self.dtype = dtype
        self.device = device

    @property
    def shape(self):
        return self.array.shape

    def __getitem__(self, index):
        return FakeDeviceTensor(
            self.array[index],
            dtype=self.dtype,
            device=self.device,
        )

    def copy_(self, other):
        self.array[...] = other.array
        return self

    def detach(self):
        return self

    def index_select(self, dimension, indices):
        assert dimension == 0
        return FakeDeviceTensor(
            self.array[indices.array],
            dtype=self.dtype,
            device=self.device,
        )

    def numpy(self):
        return self.array

    def to(self, *args, device=None, dtype=None):
        if args:
            assert len(args) == 1
            device = args[0]
        return FakeDeviceTensor(
            self.array,
            dtype=self.dtype if dtype is None else dtype,
            device=self.device if device is None else device,
        )

    def view(self, dtype):
        return FakeDeviceTensor(
            self.array,
            dtype=dtype,
            device=self.device,
        )


class FakeTorchRuntime:
    float16 = object()
    bfloat16 = object()
    long = object()

    @staticmethod
    def empty(shape, *, dtype, device):
        return FakeDeviceTensor(
            np.empty(shape, dtype=np.uint16),
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def from_numpy(array):
        return FakeDeviceTensor(array)

    @staticmethod
    def tensor(array, *, dtype, device):
        return FakeDeviceTensor(
            np.asarray(array),
            dtype=dtype,
            device=device,
        )


def test_cpu_backend_returns_slot_indices_and_copies_kv_rows():
    kv_cache = np.arange(6 * 4, dtype=np.float16).reshape(6, 4)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=3, policy_name="lru", seed=1)

    result = backend.ensure_on_device(np.array([2, 4, 2], dtype=np.int32))

    assert result.hits == 1
    assert result.misses == 2
    assert result.evictions == 0
    assert result.slot_indices.shape == (3,)
    assert int(result.slot_indices[0]) == int(result.slot_indices[2])
    np.testing.assert_array_equal(backend.kv_slots[result.slot_indices[0]], kv_cache[2])
    np.testing.assert_array_equal(backend.kv_slots[result.slot_indices[1]], kv_cache[4])
    np.testing.assert_array_equal(result.topk_kv[0], kv_cache[2])
    assert backend.position_to_slot[2] == int(result.slot_indices[0])


def test_cpu_backend_copies_raw_bfloat16_bits_without_conversion():
    kv_cache = np.arange(6 * 4, dtype=np.uint16).reshape(6, 4)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=3, policy_name="lru", seed=1)

    result = backend.ensure_on_device(np.array([2, 4], dtype=np.int32))

    assert backend.kv_slots.dtype == np.uint16
    np.testing.assert_array_equal(result.topk_kv[0], kv_cache[2])


def test_torch_dtype_for_bfloat16():
    fake = SimpleNamespace(float16=object(), bfloat16=object())

    assert _torch_dtype_for(fake, "bfloat16") is fake.bfloat16
    with pytest.raises(ValueError, match="unsupported logical dtype"):
        _torch_dtype_for(fake, "float32")


def test_torch_npu_backend_reinterprets_raw_bfloat16_rows(monkeypatch):
    class FakeRowTensor:
        def __init__(self, array):
            self.array = array
            self.view_dtype = None
            self.device = None

        def view(self, dtype):
            self.view_dtype = dtype
            return self

        def to(self, *, device):
            self.device = device
            return self

    class FakeSlot:
        def __init__(self):
            self.row_tensor = None

        def copy_(self, row_tensor):
            self.row_tensor = row_tensor

    class FakeSlots:
        def __init__(self, shape, dtype, device):
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self.slots = [FakeSlot() for _ in range(shape[0])]

        def __getitem__(self, index):
            return self.slots[index]

    class FakeTorch:
        float16 = object()
        bfloat16 = object()
        long = object()

        @staticmethod
        def empty(shape, *, dtype, device):
            return FakeSlots(shape, dtype, device)

        @staticmethod
        def from_numpy(array):
            return FakeRowTensor(array)

    fake_torch = FakeTorch()
    monkeypatch.setattr("kvbuffer.backends.torch_npu._load_torch", lambda: fake_torch)
    kv_cache = np.arange(6 * 4, dtype=np.uint16).reshape(6, 4)
    backend = TorchNpuKvBuffer(
        kv_cache=kv_cache,
        buffer_size=3,
        policy_name="lru",
        seed=1,
        logical_dtype="bfloat16",
    )

    backend._copy_row_to_slot(position=2, slot=0)

    copied = backend.kv_slots[0].row_tensor
    assert backend.kv_slots.dtype is fake_torch.bfloat16
    np.testing.assert_array_equal(copied.array, kv_cache[2])
    assert copied.view_dtype is fake_torch.bfloat16
    assert copied.device == "npu:0"


def test_cpu_backend_evicts_old_position_and_reuses_slot():
    kv_cache = np.arange(5 * 3, dtype=np.float16).reshape(5, 3)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=2, policy_name="lru", seed=1)

    backend.ensure_on_device([0, 1])
    backend.ensure_on_device([0])
    result = backend.ensure_on_device([2])

    assert result.misses == 1
    assert result.evictions == 1
    assert 0 in backend.position_to_slot
    assert 1 not in backend.position_to_slot
    assert 2 in backend.position_to_slot
    np.testing.assert_array_equal(
        backend.kv_slots[backend.position_to_slot[2]],
        kv_cache[2],
    )


def test_cpu_backend_rejects_out_of_range_position():
    kv_cache = np.zeros((4, 2), dtype=np.float16)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=2, policy_name="lru", seed=1)

    with pytest.raises(IndexError, match="position 4 is outside kv_cache range"):
        backend.ensure_on_device([4])


def test_cpu_backend_validates_entire_batch_before_mutation():
    kv_cache = np.arange(4 * 2, dtype=np.float16).reshape(4, 2)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=2, policy_name="lru", seed=1)

    with pytest.raises(IndexError, match="position 4 is outside kv_cache range"):
        backend.ensure_on_device([0, 4])

    assert backend.position_to_slot == {}
    assert backend.buffer_positions == set()
    assert backend.free_slots == [0, 1]
    assert backend.hits == backend.misses == backend.evictions == 0
    assert backend.request_index == 0
    assert backend.misses_per_step == []
    assert backend.unique_requested == set()


def test_cpu_backend_rejects_oversized_unique_batch_without_mutation():
    kv_cache = np.arange(4 * 2, dtype=np.float16).reshape(4, 2)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=2, policy_name="lru", seed=1)

    with pytest.raises(ValueError, match="unique positions.*buffer capacity"):
        backend.ensure_on_device([0, 1, 2])

    assert backend.position_to_slot == {}
    assert backend.buffer_positions == set()
    assert backend.free_slots == [0, 1]
    assert backend.hits == backend.misses == backend.evictions == 0
    assert backend.request_index == 0
    assert backend.misses_per_step == []
    assert backend.unique_requested == set()


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_cpu_backend_pins_all_requested_positions(policy_name):
    kv_cache = np.arange(6 * 3, dtype=np.float16).reshape(6, 3)
    trace = [[0, 1, 2], [0, 3, 1]]
    backend = CpuKvBuffer(
        kv_cache=kv_cache,
        buffer_size=3,
        policy_name=policy_name,
        seed=1,
        trace_positions=trace,
    )
    backend.ensure_on_device(trace[0])

    requested = np.array(trace[1], dtype=np.int32)
    result = backend.ensure_on_device(requested)

    assert result.hits == 2
    assert result.misses == 1
    assert result.evictions == 1
    assert set(requested.tolist()) <= backend.buffer_positions
    for index, position in enumerate(requested):
        slot = int(result.slot_indices[index])
        assert backend.slot_to_position[slot] == int(position)
        np.testing.assert_array_equal(result.topk_kv[index], kv_cache[position])


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
@pytest.mark.parametrize("backend_name", ("cpu", "fake_npu"))
def test_backend_preserves_three_batches_of_requested_positions(
    monkeypatch,
    backend_name,
    policy_name,
):
    trace = [[0, 1, 2], [0, 3, 1], [2, 3, 4]]
    kv_cache = np.arange(6 * 3, dtype=np.uint16).reshape(6, 3)
    if backend_name == "cpu":
        backend = CpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name=policy_name,
            seed=1,
            trace_positions=trace,
        )
    else:
        fake_torch = FakeTorchRuntime()
        monkeypatch.setattr(
            "kvbuffer.backends.torch_npu._load_torch",
            lambda: fake_torch,
        )
        backend = TorchNpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name=policy_name,
            seed=1,
            trace_positions=trace,
            logical_dtype="bfloat16",
        )

    for row in trace:
        result = backend.ensure_on_device(np.asarray(row, dtype=np.int32))
        assert set(row) <= backend.buffer_positions
        actual = result.topk_kv if backend_name == "cpu" else result.topk_kv.array
        np.testing.assert_array_equal(actual, kv_cache[row])

    assert backend.hits + backend.misses == 9


@pytest.mark.parametrize("backend_name", ("cpu", "fake_npu"))
def test_backend_computes_eviction_candidates_once_per_batch(
    monkeypatch,
    backend_name,
):
    class DifferenceCountingSet(set):
        difference_calls = 0

        def difference(self, *others):
            self.difference_calls += 1
            return super().difference(*others)

    trace = [[0, 1, 2], [3, 4, 5]]
    kv_cache = np.arange(6 * 2, dtype=np.uint16).reshape(6, 2)
    if backend_name == "cpu":
        backend = CpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name="lru",
            seed=1,
        )
    else:
        fake_torch = FakeTorchRuntime()
        monkeypatch.setattr(
            "kvbuffer.backends.torch_npu._load_torch",
            lambda: fake_torch,
        )
        backend = TorchNpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name="lru",
            seed=1,
            logical_dtype="bfloat16",
        )

    backend.ensure_on_device(np.asarray(trace[0], dtype=np.int32))
    residents = DifferenceCountingSet(backend.buffer_positions)
    backend.buffer_positions = residents

    backend.ensure_on_device(np.asarray(trace[1], dtype=np.int32))

    assert residents.difference_calls == 1


@pytest.mark.parametrize(
    "policy_name",
    ("lfu", "fifo", "random", "oracle_next_use"),
)
@pytest.mark.parametrize("backend_name", ("cpu", "fake_npu"))
def test_backend_starts_one_policy_candidate_index_per_batch(
    monkeypatch,
    backend_name,
    policy_name,
):
    kv_cache = np.arange(6 * 2, dtype=np.uint16).reshape(6, 2)
    if backend_name == "cpu":
        backend = CpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name=policy_name,
            seed=1,
        )
    else:
        fake_torch = FakeTorchRuntime()
        monkeypatch.setattr(
            "kvbuffer.backends.torch_npu._load_torch",
            lambda: fake_torch,
        )
        backend = TorchNpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=3,
            policy_name=policy_name,
            seed=1,
            logical_dtype="bfloat16",
        )
    backend.ensure_on_device(np.array([0, 1, 2], dtype=np.int32))
    begin_batch = backend.policy.begin_batch
    begin_calls = 0

    def record_begin_batch(*args, **kwargs):
        nonlocal begin_calls
        begin_calls += 1
        return begin_batch(*args, **kwargs)

    monkeypatch.setattr(
        backend.policy,
        "begin_batch",
        record_begin_batch,
    )

    backend.ensure_on_device(np.array([3, 4, 5], dtype=np.int32))

    assert begin_calls == 1


def test_fake_npu_backend_rejects_oversized_batch_without_mutation(monkeypatch):
    fake_torch = FakeTorchRuntime()
    monkeypatch.setattr("kvbuffer.backends.torch_npu._load_torch", lambda: fake_torch)
    kv_cache = np.arange(4 * 2, dtype=np.uint16).reshape(4, 2)
    backend = TorchNpuKvBuffer(
        kv_cache=kv_cache,
        buffer_size=2,
        policy_name="lru",
        seed=1,
        logical_dtype="bfloat16",
    )

    with pytest.raises(ValueError, match="unique positions.*buffer capacity"):
        backend.ensure_on_device(np.array([0, 1, 2], dtype=np.int32))

    assert backend.position_to_slot == {}
    assert backend.buffer_positions == set()
    assert backend.free_slots == [0, 1]
    assert backend.hits == backend.misses == backend.evictions == 0
    assert backend.request_index == 0
    assert backend.misses_per_step == []
    assert backend.unique_requested == set()


def test_fake_npu_backend_returns_pinned_raw_bfloat16_rows(monkeypatch):
    fake_torch = FakeTorchRuntime()
    monkeypatch.setattr("kvbuffer.backends.torch_npu._load_torch", lambda: fake_torch)
    kv_cache = np.arange(6 * 3, dtype=np.uint16).reshape(6, 3)
    trace = [[0, 1, 2], [0, 3, 1]]
    backend = TorchNpuKvBuffer(
        kv_cache=kv_cache,
        buffer_size=3,
        policy_name="fifo",
        seed=1,
        trace_positions=trace,
        logical_dtype="bfloat16",
    )
    backend.ensure_on_device(np.array(trace[0], dtype=np.int32))

    requested = np.array(trace[1], dtype=np.int32)
    result = backend.ensure_on_device(requested)

    assert result.hits == 2
    assert result.misses == 1
    assert result.evictions == 1
    assert result.slot_indices.device == "npu:0"
    assert result.topk_kv.device == "npu:0"
    np.testing.assert_array_equal(result.topk_kv.array, kv_cache[requested])
    for slot, position in zip(
        result.slot_indices.array,
        requested,
        strict=True,
    ):
        assert backend.slot_to_position[int(slot)] == int(position)


def test_torch_npu_backend_reports_missing_runtime(monkeypatch):
    real_import_module = importlib.import_module

    def fake_import_module(name):
        if name in {"torch", "torch_npu"}:
            raise ModuleNotFoundError(name)
        return real_import_module(name)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    kv_cache = np.zeros((4, 2), dtype=np.float16)

    with pytest.raises(RuntimeError, match="torch_npu backend requires"):
        TorchNpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=2,
            policy_name="lru",
            seed=1,
            device="npu:0",
        )
