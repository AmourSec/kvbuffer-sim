from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(dataset: Path) -> dict[str, Any]:
    manifest_path = dataset / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must contain an object")
    return manifest


def _kv_cache_name(manifest: dict[str, Any]) -> str:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest files section is missing")
    name = files.get("kv_cache")
    if not isinstance(name, str) or not name or "/" in name or "\\" in name:
        raise ValueError("manifest files.kv_cache must be a safe file name")
    return name


def _expected_hash(manifest: dict[str, Any], kv_cache_name: str) -> str:
    hashes = manifest.get("file_hashes")
    if not isinstance(hashes, dict):
        raise ValueError("manifest file_hashes section is missing")
    value = hashes.get(kv_cache_name)
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"manifest file_hashes.{kv_cache_name} is missing")
    return value


def _part_paths(parts_dir: Path, kv_cache_name: str) -> list[Path]:
    if not parts_dir.is_dir():
        raise FileNotFoundError(f"missing shard directory: {parts_dir}")
    parts = sorted(parts_dir.glob(f"{kv_cache_name}.part-*"))
    if not parts:
        raise FileNotFoundError(f"missing KV cache shards in: {parts_dir}")
    for part in parts:
        if not part.is_file():
            raise ValueError(f"KV cache shard is not a regular file: {part}")
    return parts


def materialize_dataset(dataset: Path) -> dict[str, Any]:
    dataset = dataset.resolve(strict=True)
    manifest = _load_manifest(dataset)
    kv_cache_name = _kv_cache_name(manifest)
    expected = _expected_hash(manifest, kv_cache_name)
    target = dataset / kv_cache_name

    if target.exists():
        actual = _sha256_file(target)
        if actual != expected:
            raise ValueError(
                f"existing {target} sha256 mismatch: expected {expected}, got {actual}",
            )
        return {
            "ok": True,
            "status": "exists",
            "dataset": str(dataset),
            "target": str(target),
            "sha256": actual,
        }

    parts = _part_paths(dataset / f"{kv_cache_name}.parts", kv_cache_name)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{kv_cache_name}.",
            suffix=".tmp",
            dir=dataset,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            for part in parts:
                with part.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        actual = _sha256_file(temporary)
        if actual != expected:
            raise ValueError(
                f"materialized {kv_cache_name} sha256 mismatch: "
                f"expected {expected}, got {actual}",
            )
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return {
        "ok": True,
        "status": "materialized",
        "dataset": str(dataset),
        "target": str(target),
        "sha256": expected,
        "parts": [str(part) for part in parts],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Restore a dataset KV cache from git-friendly shards",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    try:
        result = materialize_dataset(args.dataset)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2

    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
