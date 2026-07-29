from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from kvbuffer.bfloat16 import analyze_bf16_finiteness, assert_finite_bf16
from kvbuffer.config import DatasetPreset, ModelProfile
from kvbuffer import atomic_directory as _atomic_directory
from kvbuffer.atomic_directory import (
    DirectoryActivationConflictError as DatasetActivationConflictError,
    DirectoryActivationCommittedError as DatasetActivationCommittedError,
    DirectoryRecoveryError as DatasetRecoveryError,
    OutputState as _OutputState,
    new_owned_directory as _new_owned_directory,
    prepare_output as _prepare_output,
    release_output_reservation as _release_output_reservation,
    remove_owned_path as _remove_owned_path,
)
from kvbuffer.dataset import DatasetReader
from kvbuffer.dataset_integrity import (
    canonical_content_digests,
    canonical_dataset_id,
    canonical_generation_parameters,
    entry_is_junction as _entry_is_junction,
    path_is_junction as _path_is_junction,
    sha256_file,
    validate_canonical_glm52_profile,
    validate_canonical_segment_provenance,
    validate_canonical_source_records,
    validate_canonical_tokenizer_identity,
    validate_glm52_preset,
)
from kvbuffer.glm52_text import SourceSegment, TokenizedCorpus, build_tokenized_corpus
from kvbuffer.hf_tokenizer import HfTokenizerAdapter
from kvbuffer.kv import create_kv_memmap, open_kv_memmap
from kvbuffer.overlap_trace import (
    DEFAULT_OVERLAP_RATIOS,
    OverlapTargets,
    OverlapTrace,
    generate_overlap_trace,
)
from kvbuffer.simulator import simulate_trace
from kvbuffer.validation import analyze_overlap_trace, assert_valid_overlap_report


_KV_CHUNK_SIZE = 1024
_directory_is_empty = _atomic_directory.directory_is_empty


def _activate_staged_dataset(
    temp: Path,
    output: Path,
    state: _OutputState,
) -> None:
    original_directory_is_empty = _atomic_directory.directory_is_empty
    _atomic_directory.directory_is_empty = _directory_is_empty
    try:
        _atomic_directory.activate_staged_directory(temp, output, state)
    except DatasetActivationCommittedError as error:
        raise DatasetActivationCommittedError(
            str(error).replace("new directory active", "new dataset active")
        ) from error
    finally:
        _atomic_directory.directory_is_empty = original_directory_is_empty


def _validate_inputs(
    preset: DatasetPreset,
    profile: ModelProfile,
    segments: list[SourceSegment],
    tokenizer: HfTokenizerAdapter,
    source_records: list[dict[str, Any]] | None,
) -> list[str]:
    validate_canonical_glm52_profile(profile)
    validate_glm52_preset(preset)
    validate_canonical_tokenizer_identity(
        tokenizer.model_id,
        tokenizer.revision,
        tokenizer.vocab_size,
    )
    records = list(source_records or [])
    hashes = validate_canonical_source_records(records)
    validate_canonical_segment_provenance(
        (
            {
                "source_id": segment.source.source_id,
                "source_title": segment.source.title,
                "ebook_id": segment.source.ebook_id,
                "author": segment.source.author,
                "url": segment.source.url,
                "license": segment.source.license,
                "conversation_id": segment.conversation_id,
                "turn_id": segment.turn_id,
            }
            for segment in segments
        ),
        records,
    )
    return hashes


def _text_records(corpus: TokenizedCorpus) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for segment in corpus.segments:
        start = int(segment["char_start"])
        end = int(segment["char_end"])
        records.append(
            {
                "segment_id": int(segment["segment_id"]),
                "source_id": segment["source_id"],
                "ebook_id": int(segment["ebook_id"]),
                "source_title": segment["title"],
                "author": segment["author"],
                "url": segment["url"],
                "license": segment["license"],
                "conversation_id": int(segment["conversation_id"]),
                "turn_id": int(segment["turn_id"]),
                "speaker": segment["speaker"],
                "corpus_char_start": start,
                "corpus_char_end": end,
                "text": corpus.text[start:end],
            }
        )
    return records


def _write_text_jsonl(path: Path, corpus: TokenizedCorpus) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in _text_records(corpus):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_persisted_trace(path: Path) -> OverlapTrace:
    with np.load(path, allow_pickle=False) as request:
        return OverlapTrace(
            positions=np.array(request["positions"], copy=True),
            scores=np.array(request["scores"], copy=True),
            reuse_age=np.array(request["reuse_age"], copy=True),
            query_positions=np.array(request["query_positions"], copy=True),
            history_positions=np.array(request["history_positions"], copy=True),
            history_query_positions=np.array(
                request["history_query_positions"],
                copy=True,
            ),
        )


def _hash_persistent_files(dataset_dir: Path) -> dict[str, str]:
    if dataset_dir.is_symlink():
        raise ValueError("staged dataset root must not be a symlink")
    if _path_is_junction(dataset_dir):
        raise ValueError("staged dataset root must not be a junction")

    paths: list[Path] = []
    pending = [dataset_dir]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(dataset_dir)
                if entry.is_symlink():
                    raise ValueError(
                        "staged persistent tree must not contain symlink: "
                        f"{relative.as_posix()}"
                    )
                if _entry_is_junction(entry):
                    raise ValueError(
                        "staged persistent tree must not contain junction: "
                        f"{relative.as_posix()}"
                    )
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    if relative != Path("manifest.json"):
                        paths.append(path)
                else:
                    raise ValueError(
                        "staged persistent tree has unsupported entry: "
                        f"{relative.as_posix()}"
                    )

    file_hashes: dict[str, str] = {}
    for path in sorted(
        paths,
        key=lambda item: item.relative_to(dataset_dir).as_posix(),
    ):
        relative = path.relative_to(dataset_dir).as_posix()
        if path.is_symlink():
            raise ValueError(
                f"staged persistent tree must not contain symlink: {relative}"
            )
        if _path_is_junction(path):
            raise ValueError(
                f"staged persistent tree must not contain junction: {relative}"
            )
        file_hashes[relative] = sha256_file(path)
    return file_hashes


def _verify_staged_dataset(
    dataset_dir: Path,
    targets: OverlapTargets,
    preset: DatasetPreset,
    file_hashes: dict[str, str],
) -> None:
    for relative_path, expected_hash in file_hashes.items():
        path = dataset_dir / relative_path
        if path.is_symlink():
            raise ValueError(
                f"staged persistent tree must not contain symlink: {relative_path}"
            )
        if _path_is_junction(path):
            raise ValueError(
                f"staged persistent tree must not contain junction: {relative_path}"
            )
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(f"file hash mismatch for {relative_path}")

    persisted_trace = _load_persisted_trace(dataset_dir / "requests.npz")
    persisted_report = analyze_overlap_trace(
        persisted_trace,
        targets,
        seq_len=preset.seq_len,
    )
    assert_valid_overlap_report(persisted_report)

    with DatasetReader(dataset_dir) as reader:
        reader.token_record(0)
        reader.kv(0)
        reader.request_positions(0)


def build_glm52_dataset(
    output_dir: str | Path,
    *,
    segments: list[SourceSegment],
    tokenizer: HfTokenizerAdapter,
    preset: DatasetPreset,
    profile: ModelProfile,
    source_records: list[dict[str, Any]] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    output = Path(output_dir)
    _validate_inputs(
        preset,
        profile,
        segments,
        tokenizer,
        source_records,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output_state = _prepare_output(output, force)
    try:
        temp = _new_owned_directory(
            output.parent,
            f".{output.name}.building-",
        )
    except Exception:
        _release_output_reservation(output, output_state)
        raise
    try:
        corpus = build_tokenized_corpus(segments, tokenizer, preset.seq_len)
        if np.any(corpus.tokens >= profile.vocab_size):
            raise ValueError("token IDs must be within the canonical vocab")
        corpus_path = temp / "corpus.txt"
        text_path = temp / "text.jsonl"
        tokens_path = temp / "tokens.npy"
        token_index_path = temp / "token_index.npy"
        tokenizer_path = temp / "tokenizer"
        kv_path = temp / "kv_cache.bf16"
        requests_path = temp / "requests.npz"
        report_path = temp / "overlap_report.json"
        manifest_path = temp / "manifest.json"

        corpus_path.write_text(corpus.text, encoding="utf-8")
        _write_text_jsonl(text_path, corpus)
        np.save(tokens_path, corpus.tokens, allow_pickle=False)
        np.save(token_index_path, corpus.token_index, allow_pickle=False)
        tokenizer.save_pretrained(tokenizer_path)
        create_kv_memmap(
            kv_path,
            tokens=corpus.tokens,
            profile=profile,
            seed=preset.seed,
            chunk_size=_KV_CHUNK_SIZE,
        )
        kv_storage = open_kv_memmap(
            kv_path,
            seq_len=preset.seq_len,
            kv_width=profile.kv_width,
            logical_dtype="bfloat16",
        )
        try:
            kv_finite = analyze_bf16_finiteness(
                kv_storage,
                chunk_rows=_KV_CHUNK_SIZE,
            )
        finally:
            mmap = getattr(kv_storage, "_mmap", None)
            if mmap is not None:
                mmap.close()
        assert_finite_bf16(kv_finite)

        targets = OverlapTargets.from_ratios(
            preset.topk,
            DEFAULT_OVERLAP_RATIOS,
        )
        trace = generate_overlap_trace(
            tokens=corpus.tokens,
            segment_ids=corpus.token_index["segment_id"],
            topk=preset.topk,
            decode_steps=preset.decode_steps,
            history_steps=preset.history_steps,
            first_query_position=int(preset.first_query_position),
            targets=targets,
            seed=preset.seed,
        )
        np.savez_compressed(
            requests_path,
            positions=trace.positions,
            scores=trace.scores,
            reuse_age=trace.reuse_age,
            query_positions=trace.query_positions,
            history_positions=trace.history_positions,
            history_query_positions=trace.history_query_positions,
        )

        persisted_trace = _load_persisted_trace(requests_path)
        report = analyze_overlap_trace(
            persisted_trace,
            targets,
            seq_len=preset.seq_len,
        )
        assert_valid_overlap_report(report)
        text_records = _text_records(corpus)
        trace_arrays = {
            "positions": persisted_trace.positions,
            "scores": persisted_trace.scores,
            "reuse_age": persisted_trace.reuse_age,
            "query_positions": persisted_trace.query_positions,
            "history_positions": persisted_trace.history_positions,
            "history_query_positions": persisted_trace.history_query_positions,
        }
        generation = canonical_generation_parameters(
            preset,
            profile,
            numpy_version=np.__version__,
        )
        content_digests = canonical_content_digests(
            corpus=corpus.text,
            segments=text_records,
            tokens=corpus.tokens,
            token_index=corpus.token_index,
            trace_arrays=trace_arrays,
        )
        dataset_id = canonical_dataset_id(
            preset=preset.to_dict(),
            profile=profile.to_dict(),
            sources=list(source_records or []),
            tokenizer={
                "model_id": tokenizer.model_id,
                "revision": tokenizer.revision,
                "vocab_size": tokenizer.vocab_size,
            },
            generation=generation,
            content_digests=content_digests,
        )
        report.update(
            {
                "dataset_path": ".",
                "schema_version": 2,
                "dataset_id": dataset_id,
                "baseline_lru": simulate_trace(
                    positions=persisted_trace.positions,
                    buffer_size=preset.buffer_size,
                    policy_name="lru",
                    kv_bytes_per_token=profile.kv_width * 2,
                    seed=preset.seed,
                ),
                "kv_finite": kv_finite,
                "generation": generation,
                "content_digests": content_digests,
            }
        )
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        files = {
            "manifest": "manifest.json",
            "corpus": "corpus.txt",
            "text": "text.jsonl",
            "tokens": "tokens.npy",
            "token_index": "token_index.npy",
            "tokenizer": "tokenizer",
            "kv_cache": "kv_cache.bf16",
            "requests": "requests.npz",
            "overlap_report": "overlap_report.json",
        }
        file_hashes = _hash_persistent_files(temp)
        manifest = {
            "schema_version": 2,
            "dataset_id": dataset_id,
            "preset": preset.to_dict(),
            "model": profile.to_dict(),
            "tokenizer": {
                "model_id": tokenizer.model_id,
                "revision": tokenizer.revision,
                "snapshot": "tokenizer",
            },
            "sources": list(source_records or []),
            "generation": generation,
            "content_digests": content_digests,
            "tokenization": {
                "add_special_tokens": False,
                "offset_mapping": "corpus-global-half-open",
                "truncation": "token-boundary",
                "repeat_segments": False,
            },
            "kv": {
                "logical_dtype": "bfloat16",
                "storage_dtype": "uint16",
                "shape": [preset.seq_len, profile.kv_width],
                "row_bytes": profile.kv_width * 2,
                "file_bytes": preset.seq_len * profile.kv_width * 2,
                "chunk_size": _KV_CHUNK_SIZE,
                "distribution": "clipped_normal_std_0.25",
                "seed": preset.seed,
                "numpy_version": np.__version__,
                "finite_check": kv_finite,
            },
            "trace": {
                "target_ratios": list(DEFAULT_OVERLAP_RATIOS),
                "target_counts": list(targets.cumulative_counts),
                "age_counts": list(targets.age_counts),
            },
            "files": files,
            "file_hashes": file_hashes,
            "overlap_summary": report,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        _verify_staged_dataset(temp, targets, preset, file_hashes)
        _activate_staged_dataset(temp, output, output_state)
        return manifest
    except (
        DatasetActivationCommittedError,
        DatasetActivationConflictError,
        DatasetRecoveryError,
    ):
        raise
    except Exception:
        _remove_owned_path(temp)
        _release_output_reservation(output, output_state)
        raise
