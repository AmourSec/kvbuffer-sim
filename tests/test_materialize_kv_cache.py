from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]


def load_materialize_module():
    path = ROOT / "scripts" / "materialize_kv_cache.py"
    spec = importlib.util.spec_from_file_location("materialize_kv_cache", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(dataset: Path, *, payload: bytes) -> None:
    (dataset / "manifest.json").write_text(
        json.dumps(
            {
                "files": {"kv_cache": "kv_cache.bf16"},
                "file_hashes": {"kv_cache.bf16": _sha256(payload)},
            },
        ),
        encoding="utf-8",
    )


def test_materialize_rebuilds_kv_cache_from_ordered_parts(tmp_path):
    module = load_materialize_module()
    dataset = tmp_path / "dataset"
    parts = dataset / "kv_cache.bf16.parts"
    parts.mkdir(parents=True)
    payload = b"first-" + bytes(range(64)) + b"-last"
    _write_manifest(dataset, payload=payload)
    (parts / "kv_cache.bf16.part-00000").write_bytes(payload[:20])
    (parts / "kv_cache.bf16.part-00001").write_bytes(payload[20:])

    result = module.materialize_dataset(dataset)

    assert result["ok"] is True
    assert result["status"] == "materialized"
    assert (dataset / "kv_cache.bf16").read_bytes() == payload
    assert result["sha256"] == _sha256(payload)


def test_materialize_skips_existing_kv_cache_with_expected_hash(tmp_path):
    module = load_materialize_module()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    payload = b"already-present"
    _write_manifest(dataset, payload=payload)
    (dataset / "kv_cache.bf16").write_bytes(payload)

    result = module.materialize_dataset(dataset)

    assert result["ok"] is True
    assert result["status"] == "exists"
    assert result["sha256"] == _sha256(payload)


def test_materialize_cli_fails_when_parts_are_missing(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_manifest(dataset, payload=b"missing")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/materialize_kv_cache.py",
            "--dataset",
            str(dataset),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "missing shard directory" in payload["error"]
