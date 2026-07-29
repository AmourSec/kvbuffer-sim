import json
import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from kvbuffer.bfloat16 import float32_to_bf16_bits
from scripts import check_torch_npu_backend, run_simulation


def test_check_torch_npu_backend_reports_structured_runtime_error():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_torch_npu_backend.py",
            "--device",
            "npu:0",
            "--buffer-size",
            "4",
            "--topk",
            "2",
            "--kv-width",
            "8",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["backend"] == "torch_npu"
    assert payload["device"] == "npu:0"
    assert payload["stage"] == "runtime"
    assert "torch_npu backend requires" in payload["error"]


def test_910c_smoke_shell_script_invokes_expected_commands():
    script = Path("scripts/run_910c_smoke.sh")

    assert script.exists()
    content = script.read_text(encoding="utf-8")
    assert '"${PYTHON}" "${REPO_ROOT}/scripts/materialize_kv_cache.py"' in content
    assert '"${PYTHON}" "${REPO_ROOT}/scripts/check_torch_npu_backend.py"' in content
    assert '"${PYTHON}" "${REPO_ROOT}/scripts/validate_dataset.py"' in content
    assert "--backend torch_npu" in content
    assert '--device "${DEVICE}"' in content
    assert 'DTYPE="${DTYPE:-bfloat16}"' in content
    assert '--dtype "${DTYPE}"' in content
    assert 'DATASET="${DATASET:-${REPO_ROOT}/datasets/glm52-128k-overlap}"' in content
    assert 'BUFFER_SIZE="${BUFFER_SIZE:-8192}"' in content
    assert "generate_dataset.py" not in content
    assert content.index("materialize_kv_cache.py") < content.index(
        "validate_dataset.py"
    )
    assert content.index("validate_dataset.py") < content.index(
        "check_torch_npu_backend.py"
    )


def test_910c_smoke_fails_closed_when_formal_manifest_is_missing(tmp_path):
    marker = tmp_path / "python-was-called"
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/usr/bin/env sh\n"
        f"touch {marker}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    result = subprocess.run(
        ["bash", "scripts/run_910c_smoke.sh"],
        env={
            **os.environ,
            "DATASET": str(tmp_path / "missing"),
            "PYTHON": str(fake_python),
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "formal dataset manifest is missing" in result.stderr
    assert not marker.exists()


def test_run_check_bfloat16_uses_raw_bits_with_fake_backend(monkeypatch):
    class FakeTensor:
        def __init__(self, values, device="npu:0"):
            self.values = values
            self.device = device
            self.shape = values.shape

        def detach(self):
            return self

        def to(self, device):
            return self

        def view(self, dtype):
            assert dtype == "torch.uint16"
            return self

        def numpy(self):
            return self.values

    class FakeBackend:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.torch = SimpleNamespace(uint16="torch.uint16")
            self.kv_slots = SimpleNamespace(
                dtype="torch.bfloat16",
                device=kwargs["device"],
                shape=(kwargs["buffer_size"], kwargs["kv_cache"].shape[1]),
            )
            self.calls = 0
            self.instances.append(self)

        def prepare_positions(self, positions):
            return FakeTensor(positions)

        def ensure_on_device(self, positions):
            self.calls += 1
            count = len(positions.values)
            values = np.array(
                self.kwargs["kv_cache"][positions.values],
                copy=True,
            )
            return SimpleNamespace(
                hits=0 if self.calls == 1 else count,
                misses=count if self.calls == 1 else 0,
                evictions=0,
                slot_indices=FakeTensor(np.arange(count, dtype=np.int64)),
                topk_kv=FakeTensor(values),
            )

    assert "dtype" in inspect.signature(check_torch_npu_backend.run_check).parameters
    monkeypatch.setattr(check_torch_npu_backend, "TorchNpuKvBuffer", FakeBackend)

    exit_code, payload = check_torch_npu_backend.run_check(
        device="npu:0",
        buffer_size=4,
        topk=2,
        kv_width=3,
        dtype="bfloat16",
    )

    expected = float32_to_bf16_bits(np.arange(16 * 3, dtype=np.float32)).reshape(16, 3)
    backend = FakeBackend.instances[0]
    assert exit_code == 0
    assert payload["ok"] is True
    assert payload["first_values_match"] is True
    assert payload["second_values_match"] is True
    assert backend.kwargs["logical_dtype"] == "bfloat16"
    assert backend.kwargs["kv_cache"].dtype == np.uint16
    np.testing.assert_array_equal(backend.kwargs["kv_cache"], expected)


def test_run_check_rejects_bfloat16_value_corruption_with_fake_backend(monkeypatch):
    class FakeTensor:
        def __init__(self, values, device="npu:0"):
            self.values = values
            self.device = device
            self.shape = values.shape

        def detach(self):
            return self

        def to(self, device):
            return self

        def view(self, dtype):
            assert dtype == "torch.uint16"
            return self

        def numpy(self):
            return self.values

    class CorruptBackend:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.torch = SimpleNamespace(uint16="torch.uint16")
            self.kv_slots = SimpleNamespace(
                dtype="torch.bfloat16",
                device=kwargs["device"],
                shape=(kwargs["buffer_size"], kwargs["kv_cache"].shape[1]),
            )
            self.calls = 0

        def prepare_positions(self, positions):
            return FakeTensor(positions)

        def ensure_on_device(self, positions):
            self.calls += 1
            values = np.array(
                self.kwargs["kv_cache"][positions.values],
                copy=True,
            )
            values[0, 0] ^= np.uint16(1)
            count = len(positions.values)
            return SimpleNamespace(
                hits=0 if self.calls == 1 else count,
                misses=count if self.calls == 1 else 0,
                evictions=0,
                slot_indices=FakeTensor(np.arange(count, dtype=np.int64)),
                topk_kv=FakeTensor(values),
            )

    monkeypatch.setattr(check_torch_npu_backend, "TorchNpuKvBuffer", CorruptBackend)

    exit_code, payload = check_torch_npu_backend.run_check(
        device="npu:0",
        buffer_size=4,
        topk=2,
        kv_width=3,
        dtype="bfloat16",
    )

    assert exit_code == 1
    assert payload["ok"] is False
    assert payload["first_values_match"] is False


def test_run_simulation_passes_reader_logical_dtype_to_torch_npu(monkeypatch):
    captured = {}

    class FakeReader:
        requests = {"positions": np.array([0, 1], dtype=np.int32)}
        model_profile = SimpleNamespace(kv_width=3)
        preset = SimpleNamespace(seed=7)
        kv_cache = np.zeros((2, 3), dtype=np.uint16)
        logical_dtype = "bfloat16"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeBackend:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(run_simulation, "DatasetReader", lambda dataset: FakeReader())
    monkeypatch.setattr(run_simulation, "TorchNpuKvBuffer", FakeBackend)
    monkeypatch.setattr(
        run_simulation,
        "simulate_trace_with_backend",
        lambda **kwargs: {"hits": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_simulation.py",
            "--dataset",
            "ignored",
            "--buffer-size",
            "2",
            "--backend",
            "torch_npu",
        ],
    )

    assert run_simulation.main() == 0
    assert captured["logical_dtype"] == "bfloat16"


def test_run_simulation_passes_oracle_trace_as_numpy_array(monkeypatch):
    positions = np.array([[0, 1], [1, 2]], dtype=np.int32)
    captured = {}

    class FakeReader:
        requests = {"positions": positions}
        model_profile = SimpleNamespace(kv_width=3)
        preset = SimpleNamespace(seed=7)
        kv_cache = np.zeros((3, 3), dtype=np.uint16)
        logical_dtype = "bfloat16"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeBackend:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        run_simulation,
        "DatasetReader",
        lambda dataset: FakeReader(),
    )
    monkeypatch.setattr(run_simulation, "CpuKvBuffer", FakeBackend)
    monkeypatch.setattr(
        run_simulation,
        "simulate_trace_with_backend",
        lambda **kwargs: {"hits": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_simulation.py",
            "--dataset",
            "ignored",
            "--policy",
            "oracle_next_use",
            "--buffer-size",
            "2",
            "--backend",
            "cpu",
        ],
    )

    assert run_simulation.main() == 0
    assert captured["trace_positions"] is positions
