from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from kvbuffer.config import DatasetPreset, ModelProfile, glm52_dsa_profile
from kvbuffer.glm52_text import GLM52_DIALOGUE_SOURCES
from kvbuffer.overlap_trace import DEFAULT_OVERLAP_RATIOS, OverlapTargets


DATASET_ID_ALGORITHM_VERSION = "glm52-schema-v2-content-id-v1"
SOURCE_ALLOCATION_ALGORITHM_VERSION = "balanced-contiguous-prefix-v1"
TRACE_ALGORITHM_VERSION = "reuse-age-overlap-score-v1"
KV_ALGORITHM_VERSION = "pcg64-clipped-normal-bf16-rne-v1"
TRACE_ARRAY_NAMES = (
    "positions",
    "scores",
    "reuse_age",
    "query_positions",
    "history_positions",
    "history_query_positions",
)


def path_is_junction(path: str | Path) -> bool:
    checker = getattr(os.path, "isjunction", None)
    return bool(checker(path)) if checker is not None else False


def entry_is_junction(entry: os.DirEntry[str]) -> bool:
    checker = getattr(entry, "is_junction", None)
    if checker is not None:
        return bool(checker())
    return path_is_junction(entry.path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _logical_array_digest(array: np.ndarray) -> str:
    if not isinstance(array, np.ndarray):
        raise ValueError("logical content values must be NumPy arrays")
    digest = hashlib.sha256()
    digest.update(_canonical_json_bytes({"shape": list(array.shape)}))

    if array.dtype.names is not None:
        digest.update(b"structured")
        for field_name in array.dtype.names:
            digest.update(_canonical_json_bytes({"field": field_name}))
            digest.update(bytes.fromhex(_logical_array_digest(array[field_name])))
        return digest.hexdigest()

    if array.dtype.kind not in {"b", "i", "u", "f"}:
        raise ValueError(
            f"unsupported logical array dtype for dataset identity: {array.dtype}"
        )
    canonical_dtype = np.dtype(
        f"<{array.dtype.kind}{array.dtype.itemsize}"
    )
    canonical = np.ascontiguousarray(
        array.astype(canonical_dtype, copy=False)
    )
    digest.update(
        _canonical_json_bytes(
            {
                "dtype": canonical_dtype.str,
            }
        )
    )
    digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def canonical_content_digests(
    *,
    corpus: str,
    segments: list[dict[str, Any]],
    tokens: np.ndarray,
    token_index: np.ndarray,
    trace_arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    if not isinstance(corpus, str):
        raise ValueError("corpus logical content must be a string")
    if not isinstance(segments, list) or any(
        not isinstance(segment, dict) for segment in segments
    ):
        raise ValueError("segments logical content must be an array of objects")
    if set(trace_arrays) != set(TRACE_ARRAY_NAMES):
        raise ValueError(
            "trace arrays for dataset identity must be exactly the six v2 arrays"
        )
    return {
        "corpus_utf8": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "segments_json": hashlib.sha256(
            _canonical_json_bytes(segments)
        ).hexdigest(),
        "tokens": _logical_array_digest(tokens),
        "token_index": _logical_array_digest(token_index),
        "trace": {
            name: _logical_array_digest(trace_arrays[name])
            for name in TRACE_ARRAY_NAMES
        },
    }


def canonical_generation_parameters(
    preset: DatasetPreset,
    profile: ModelProfile,
    *,
    numpy_version: str,
) -> dict[str, Any]:
    if not isinstance(numpy_version, str) or not numpy_version:
        raise ValueError("NumPy version must be a non-empty full version string")
    targets = OverlapTargets.from_ratios(
        preset.topk,
        DEFAULT_OVERLAP_RATIOS,
    )
    return {
        "schema_algorithm_version": DATASET_ID_ALGORITHM_VERSION,
        "source_allocation": {
            "algorithm": SOURCE_ALLOCATION_ALGORITHM_VERSION,
            "source_order": [
                source.source_id for source in GLM52_DIALOGUE_SOURCES
            ],
            "grouping": "source_id+conversation_id",
            "minimum_tokens_per_group": 1,
            "selection": "natural-order-prefix",
        },
        "kv": {
            "algorithm": KV_ALGORITHM_VERSION,
            "numpy_version": numpy_version,
            "seed": preset.seed,
            "shape": [preset.seq_len, profile.kv_width],
            "chunk_size": 1024,
            "distribution": "clipped_normal_std_0.25",
            "clip": [-2.0, 2.0],
            "logical_dtype": "bfloat16",
            "storage_dtype": "uint16",
        },
        "trace": {
            "algorithm": TRACE_ALGORITHM_VERSION,
            "seed": preset.seed,
            "seq_len": preset.seq_len,
            "topk": preset.topk,
            "decode_steps": preset.decode_steps,
            "history_steps": preset.history_steps,
            "first_query_position": preset.first_query_position,
            "target_ratios": list(DEFAULT_OVERLAP_RATIOS),
            "target_counts": list(targets.cumulative_counts),
            "age_counts": list(targets.age_counts),
        },
    }


def canonical_dataset_id(
    *,
    preset: Mapping[str, Any],
    profile: Mapping[str, Any],
    sources: list[dict[str, Any]],
    tokenizer: Mapping[str, Any],
    generation: Mapping[str, Any],
    content_digests: Mapping[str, Any],
) -> str:
    payload = json.dumps(
        {
            "schema_version": 2,
            "preset": preset,
            "profile": profile,
            "sources": sources,
            "tokenizer": tokenizer,
            "generation": generation,
            "content_digests": content_digests,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_canonical_glm52_profile(profile: ModelProfile) -> None:
    expected = glm52_dsa_profile()
    for field_name in expected.__dataclass_fields__:
        actual_value = getattr(profile, field_name)
        expected_value = getattr(expected, field_name)
        if (
            type(actual_value) is not type(expected_value)
            or actual_value != expected_value
        ):
            raise ValueError(
                "profile must match canonical GLM-5.2 profile; "
                f"{field_name}={actual_value!r}, expected {expected_value!r}"
            )
    if profile.kv_width != 576:
        raise ValueError(
            "profile must match canonical GLM-5.2 profile; kv_width must be 576"
        )


def validate_canonical_tokenizer_identity(
    model_id: Any,
    revision: Any,
    vocab_size: Any,
) -> None:
    profile = glm52_dsa_profile()
    if (
        model_id != profile.name
        or revision != profile.revision
        or isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size != profile.vocab_size
    ):
        raise ValueError(
            "canonical GLM-5.2 tokenizer must be "
            f"{profile.name}@{profile.revision} with vocab_size={profile.vocab_size}"
        )


_CANONICAL_SOURCE_RECORD_KEYS = {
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


def validate_canonical_source_records(records: Any) -> list[str]:
    if (
        not isinstance(records, list)
        or len(records) != len(GLM52_DIALOGUE_SOURCES)
    ):
        raise ValueError(
            "canonical source records must contain exactly four entries"
        )

    source_hashes: list[str] = []
    for index, (record, source) in enumerate(
        zip(records, GLM52_DIALOGUE_SOURCES, strict=True)
    ):
        if not isinstance(record, dict):
            raise ValueError(f"canonical source record {index} must be an object")
        if set(record) != _CANONICAL_SOURCE_RECORD_KEYS:
            missing = sorted(_CANONICAL_SOURCE_RECORD_KEYS - set(record))
            extra = sorted(set(record) - _CANONICAL_SOURCE_RECORD_KEYS)
            raise ValueError(
                f"canonical source record {index} keys mismatch: "
                f"missing={missing}, extra={extra}"
            )
        expected = {
            "source_id": source.source_id,
            "ebook_id": source.ebook_id,
            "title": source.title,
            "author": source.author,
            "url": source.url,
            "file": f"{source.source_id}.txt",
            "license": source.license,
        }
        for field_name, expected_value in expected.items():
            if (
                type(record[field_name]) is not type(expected_value)
                or record[field_name] != expected_value
            ):
                raise ValueError(
                    f"canonical source record {index} has invalid {field_name}"
                )
        if (
            not isinstance(record["final_url"], str)
            or not record["final_url"]
        ):
            raise ValueError(
                f"canonical source record {index} has invalid final_url"
            )
        if (
            isinstance(record["bytes"], bool)
            or not isinstance(record["bytes"], int)
            or record["bytes"] < 0
        ):
            raise ValueError(
                f"canonical source record {index} has invalid bytes"
            )
        digest = record["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(
                f"canonical source record {index} has invalid sha256"
            )
        source_hashes.append(digest)
    return source_hashes


def validate_canonical_segment_provenance(
    segments: Iterable[Mapping[str, Any]],
    source_records: list[dict[str, Any]],
) -> None:
    records_by_id = {
        record["source_id"]: (index, record)
        for index, record in enumerate(source_records)
    }
    expected_source_order = [
        source.source_id for source in GLM52_DIALOGUE_SOURCES
    ]
    actual_source_order: list[str] = []
    identities: set[tuple[str, int, int]] = set()
    previous_turn: dict[tuple[str, int], int] = {}
    current_source: str | None = None
    closed_sources: set[str] = set()
    segment_count = 0

    for segment_index, segment in enumerate(segments):
        segment_count += 1
        source_id = segment.get("source_id")
        if source_id not in records_by_id:
            raise ValueError(
                f"segment {segment_index} source_id is not canonical"
            )
        source_index, source = records_by_id[source_id]
        if source_id != current_source:
            if source_id in closed_sources:
                raise ValueError(
                    "canonical sources must each form one contiguous block"
                )
            if current_source is not None:
                closed_sources.add(current_source)
            actual_source_order.append(source_id)
            current_source = source_id

        expected_metadata = {
            "source_title": source["title"],
            "ebook_id": source["ebook_id"],
            "author": source["author"],
            "url": source["url"],
            "license": source["license"],
        }
        if any(
            type(segment.get(field_name)) is not type(expected_value)
            or segment.get(field_name) != expected_value
            for field_name, expected_value in expected_metadata.items()
        ):
            raise ValueError(
                f"segment metadata does not match manifest source at "
                f"segment {segment_index}"
            )

        conversation_id = segment.get("conversation_id")
        turn_id = segment.get("turn_id")
        if (
            isinstance(conversation_id, bool)
            or not isinstance(conversation_id, int)
            or conversation_id != source_index
        ):
            raise ValueError(
                f"segment {segment_index} conversation_id must match "
                "canonical source order"
            )
        if (
            isinstance(turn_id, bool)
            or not isinstance(turn_id, int)
            or turn_id < 0
        ):
            raise ValueError(
                "turn_id values must be strictly increasing within each "
                "source/conversation"
            )

        identity = (source_id, conversation_id, turn_id)
        if identity in identities:
            raise ValueError(
                "source/conversation/turn identity values must be unique"
            )
        identities.add(identity)
        group = (source_id, conversation_id)
        if group in previous_turn and turn_id <= previous_turn[group]:
            raise ValueError(
                "turn_id values must be strictly increasing within each "
                "source/conversation"
            )
        previous_turn[group] = turn_id

    if segment_count == 0 or actual_source_order != expected_source_order:
        raise ValueError(
            "canonical sources must each form one contiguous block in fixed order"
        )


def validate_glm52_preset(preset: DatasetPreset) -> None:
    if not isinstance(preset.name, str) or not preset.name:
        raise ValueError("preset name must be a non-empty string")

    integer_fields = (
        "seq_len",
        "topk",
        "decode_steps",
        "buffer_size",
        "seed",
        "history_steps",
    )
    for field_name in integer_fields:
        value = getattr(preset, field_name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"preset {field_name} must be an integer")
    if (
        isinstance(preset.first_query_position, bool)
        or not isinstance(preset.first_query_position, int)
    ):
        if preset.first_query_position is None:
            raise ValueError("preset first_query_position is required")
        raise ValueError("preset first_query_position must be an integer")

    if preset.seq_len <= 0:
        raise ValueError("preset seq_len must be positive")
    if preset.topk <= 0:
        raise ValueError("preset topk must be positive")
    if preset.decode_steps <= 0:
        raise ValueError("preset decode_steps must be positive")
    expected_history_steps = len(DEFAULT_OVERLAP_RATIOS)
    if preset.history_steps != expected_history_steps:
        raise ValueError(
            f"preset history_steps must equal {expected_history_steps}"
        )
    if preset.buffer_size <= 0:
        raise ValueError("preset buffer_size must be positive")
    if preset.buffer_size < preset.topk:
        raise ValueError("preset buffer_size must be at least topk")
    if preset.seed < 0:
        raise ValueError("preset seed must be non-negative")
    if preset.first_query_position - preset.history_steps < preset.topk:
        raise ValueError("preset query range cannot provide a causal topk history")
    if preset.first_query_position + preset.decode_steps > preset.seq_len:
        raise ValueError("preset formal query range exceeds seq_len")
