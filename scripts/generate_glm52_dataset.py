from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from kvbuffer.config import get_preset, glm52_dsa_profile
from kvbuffer.dataset_integrity import path_is_junction
from kvbuffer.glm52_dataset import build_glm52_dataset
from kvbuffer.glm52_text import GLM52_DIALOGUE_SOURCES, PublicTextSource, parse_play_source
from kvbuffer.hf_tokenizer import HfTokenizerAdapter


_SOURCE_RECORD_KEYS = {
    "source_id",
    "ebook_id",
    "title",
    "author",
    "url",
    "final_url",
    "file",
    "bytes",
    "sha256",
    "license",
}


def _require_simple_basename(value: Any, expected: str, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a simple basename")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        value != expected
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or len(posix_path.parts) != 1
        or any(part in {"", ".", ".."} for part in posix_path.parts)
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"{label} must be canonical source file {expected}")
    return value


def _require_source_record(record: Any, source: PublicTextSource) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"source record for {source.source_id} must be an object")
    extra_keys = sorted(set(record) - _SOURCE_RECORD_KEYS)
    if extra_keys:
        raise ValueError(
            f"source record {source.source_id} has unexpected keys: "
            + ", ".join(extra_keys)
        )
    missing_keys = sorted(_SOURCE_RECORD_KEYS - set(record))
    if missing_keys:
        raise ValueError(
            f"source record {source.source_id} is missing keys: "
            + ", ".join(missing_keys)
        )
    expected = {
        "source_id": source.source_id,
        "ebook_id": source.ebook_id,
        "title": source.title,
        "author": source.author,
        "url": source.url,
        "license": source.license,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"source record {source.source_id} has invalid {key}")
    _require_simple_basename(
        record["file"],
        f"{source.source_id}.txt",
        f"source record {source.source_id} file",
    )
    digest = record.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"source record {source.source_id} has invalid sha256")
    if type(record.get("bytes")) is not int or record["bytes"] < 0:
        raise ValueError(f"source record {source.source_id} has invalid bytes")
    if not isinstance(record.get("final_url"), str) or not record["final_url"]:
        raise ValueError(f"source record {source.source_id} has invalid final_url")
    return record


def load_sources(source_dir: Path) -> tuple[list[Any], list[dict[str, Any]]]:
    source_dir = Path(source_dir)
    if source_dir.is_symlink():
        raise ValueError(f"source directory must not be a symlink: {source_dir}")
    if path_is_junction(source_dir):
        raise ValueError(f"source directory must not be a junction: {source_dir}")
    raw_manifest = json.loads((source_dir / "sources.json").read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, list) or len(raw_manifest) != len(GLM52_DIALOGUE_SOURCES):
        raise ValueError("sources.json must contain exactly the four canonical sources")

    segments = []
    records: list[dict[str, Any]] = []
    for conversation_id, (source, raw_record) in enumerate(
        zip(GLM52_DIALOGUE_SOURCES, raw_manifest, strict=True)
    ):
        record = _require_source_record(raw_record, source)
        path = source_dir / record["file"]
        if path.is_symlink():
            raise ValueError(f"source file must not be a symlink: {path}")
        if path_is_junction(path):
            raise ValueError(f"source file must not be a junction: {path}")
        body = path.read_bytes()
        if len(body) != record["bytes"]:
            raise ValueError(f"source file byte count mismatch: {path}")
        actual_hash = hashlib.sha256(body).hexdigest()
        if actual_hash != record["sha256"]:
            raise ValueError(f"source file SHA256 mismatch: {path}")
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"source file is not UTF-8: {path}") from exc
        records.append(record)
        segments.extend(parse_play_source(text, source, conversation_id))
    return segments, records


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the canonical GLM-5.2 overlap dataset")
    parser.add_argument("--source-dir", type=Path, default=Path("data/sources/glm52-dialogue"))
    parser.add_argument("--output", type=Path, default=Path("datasets/glm52-128k-overlap"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    profile = glm52_dsa_profile()
    segments, source_records = load_sources(args.source_dir)
    tokenizer = HfTokenizerAdapter.from_pretrained(
        model_id=profile.name,
        revision=profile.revision,
        use_fast=True,
    )
    manifest = build_glm52_dataset(
        args.output,
        segments=segments,
        tokenizer=tokenizer,
        preset=get_preset("glm52-128k"),
        profile=profile,
        source_records=source_records,
        force=args.force,
    )
    print(json.dumps({
        "dataset_id": manifest["dataset_id"],
        "manifest": str(args.output / manifest["files"]["manifest"]),
        "shape": manifest["kv"]["shape"],
        "report": str(args.output / manifest["files"]["overlap_report"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
