from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from kvbuffer.config import DatasetPreset, deepseek_v3_mla_profile, glm52_dsa_profile
from kvbuffer.dataset import DatasetReader
from kvbuffer.dataset_integrity import (
    canonical_content_digests,
    canonical_dataset_id,
    canonical_generation_parameters,
)
from kvbuffer.glm52_dataset import (
    build_glm52_dataset,
    sha256_file,
)
from kvbuffer.glm52_text import (
    GLM52_DIALOGUE_SOURCES,
    PublicTextSource,
    parse_play_source,
)
from kvbuffer.hf_tokenizer import HfTokenizerAdapter
from kvbuffer.overlap_trace import (
    DEFAULT_OVERLAP_RATIOS,
    OverlapTargets,
    OverlapTrace,
)
from kvbuffer.simulator import simulate_trace
from kvbuffer.validation import analyze_overlap_trace


class FakeFastTokenizer:
    is_fast = True
    vocab_size = 154_880

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        pieces = text.split()
        offsets = []
        cursor = 0
        for piece in pieces:
            start = text.index(piece, cursor)
            offsets.append((start, start + len(piece)))
            cursor = start + len(piece)
        return {
            "input_ids": [10 + index for index in range(len(pieces))],
            "offset_mapping": offsets,
        }

    def save_pretrained(self, output):
        Path(output, "tokenizer_config.json").write_text("{}", encoding="utf-8")
        Path(output, "manifest.json").write_text(
            '{"kind": "nested tokenizer manifest"}',
            encoding="utf-8",
        )


SOURCE = GLM52_DIALOGUE_SOURCES[0]


def canonical_source_records() -> list[dict]:
    return [
        {
            "source_id": source.source_id,
            "ebook_id": source.ebook_id,
            "title": source.title,
            "author": source.author,
            "url": source.url,
            "final_url": source.url,
            "file": f"{source.source_id}.txt",
            "bytes": 1_000 + index,
            "sha256": hashlib.sha256(source.source_id.encode("ascii")).hexdigest(),
            "license": source.license,
        }
        for index, source in enumerate(GLM52_DIALOGUE_SOURCES)
    ]


def make_build_inputs():
    segments = []
    for conversation_id, source in enumerate(GLM52_DIALOGUE_SOURCES):
        repeated = "\n\n".join(
            f"SPEAKER. {source.source_id} line {index} with enough dialogue words"
            for index in range(100)
        )
        marked = (
            "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
            f"{repeated}\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***"
        )
        segments.extend(
            parse_play_source(
                marked,
                source,
                conversation_id=conversation_id,
            )
        )
    profile = glm52_dsa_profile()
    tokenizer = HfTokenizerAdapter(
        FakeFastTokenizer(),
        profile.name,
        profile.revision,
    )
    preset = DatasetPreset(
        name="glm52-test",
        seq_len=2048,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        buffer_size=128,
        seed=5,
    )
    return segments, tokenizer, preset, profile


def build_fixture(output: Path, **kwargs):
    segments, tokenizer, preset, profile = make_build_inputs()
    kwargs.setdefault("source_records", canonical_source_records())
    return build_glm52_dataset(
        output,
        segments=segments,
        tokenizer=tokenizer,
        preset=preset,
        profile=profile,
        **kwargs,
    )


@pytest.fixture(scope="module")
def built_v2_dataset(tmp_path_factory):
    output = tmp_path_factory.mktemp("glm52-dataset") / "dataset"
    build_fixture(output)
    return output


def mutable_dataset(built_v2_dataset: Path, tmp_path: Path) -> Path:
    output = tmp_path / "dataset"
    shutil.copytree(built_v2_dataset, output)
    return output


def rewrite_requests(path: Path, **updates) -> None:
    with np.load(path, allow_pickle=False) as request:
        arrays = {
            name: np.array(request[name], copy=True)
            for name in request.files
        }
    arrays.update(updates)
    np.savez_compressed(path, **arrays)


def load_requests_trace(output: Path) -> OverlapTrace:
    with np.load(output / "requests.npz", allow_pickle=False) as request:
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


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def write_manifest(output: Path, manifest: dict) -> None:
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def refresh_file_hash(output: Path, relative_path: str) -> None:
    manifest = read_manifest(output)
    manifest["file_hashes"][relative_path] = sha256_file(output / relative_path)
    write_manifest(output, manifest)


def write_coordinated_report(output: Path, report: dict) -> None:
    report_path = output / "overlap_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = read_manifest(output)
    manifest["file_hashes"]["overlap_report.json"] = sha256_file(report_path)
    manifest["overlap_summary"] = report
    write_manifest(output, manifest)


def synchronize_manifest_identity(output: Path, manifest: dict) -> None:
    tokenizer = manifest["tokenizer"]
    dataset_id = canonical_dataset_id(
        preset=manifest["preset"],
        profile=manifest["model"],
        sources=manifest["sources"],
        tokenizer={
            "model_id": tokenizer["model_id"],
            "revision": tokenizer["revision"],
            "vocab_size": manifest["model"]["vocab_size"],
        },
        generation=manifest["generation"],
        content_digests=manifest["content_digests"],
    )
    manifest["dataset_id"] = dataset_id
    report_path = output / "overlap_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["dataset_id"] = dataset_id
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest["file_hashes"]["overlap_report.json"] = sha256_file(report_path)
    manifest["overlap_summary"] = report
    write_manifest(output, manifest)


def read_segments(output: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (output / "text.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def write_segments(output: Path, segments: list[dict]) -> None:
    (output / "text.jsonl").write_text(
        "".join(json.dumps(segment) + "\n" for segment in segments),
        encoding="utf-8",
    )
    refresh_file_hash(output, "text.jsonl")


def test_build_and_read_v2_glm52_dataset(built_v2_dataset):
    output = built_v2_dataset
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 2
    assert manifest["model"]["dtype"] == "bfloat16"
    assert manifest["tokenizer"] == {
        "model_id": "zai-org/GLM-5.2",
        "revision": "f6142f127a14b58dc602592e996cd7d8ff139351",
        "snapshot": "tokenizer",
    }
    assert manifest["sources"] == canonical_source_records()
    assert (output / "kv_cache.bf16").stat().st_size == 2048 * 576 * 2
    assert manifest["overlap_summary"]["ok"] is True
    assert manifest["kv"]["finite_check"] == {
        "total_values": 2048 * 576,
        "finite_values": 2048 * 576,
        "non_finite_values": 0,
        "all_finite": True,
    }
    assert (
        manifest["overlap_summary"]["kv_finite"]
        == manifest["kv"]["finite_check"]
    )
    assert manifest["overlap_summary"]["baseline_lru"]["total_requests"] == 16 * 64
    assert manifest["overlap_summary"]["dataset_id"] == manifest["dataset_id"]
    assert manifest["overlap_summary"]["dataset_path"] == "."
    report = json.loads(
        (output / "overlap_report.json").read_text(encoding="utf-8")
    )
    assert report["dataset_path"] == "."

    with DatasetReader(output) as reader:
        assert reader.schema_version == 2
        assert reader.logical_dtype == "bfloat16"
        assert reader.kv_cache.dtype == np.uint16
        assert set(reader.requests.files) == {
            "positions",
            "scores",
            "reuse_age",
            "query_positions",
            "history_positions",
            "history_query_positions",
        }
        assert reader.requests["positions"].shape == (16, 64)
        record = reader.token_record(0)
        assert record["piece"] == reader.corpus[
            record["char_start"]:record["char_end"]
        ]
        assert record["source_title"] == SOURCE.title
        assert record["source_id"] == SOURCE.source_id
        assert record["ebook_id"] == SOURCE.ebook_id
        assert record["author"] == SOURCE.author
        assert record["url"] == SOURCE.url
        assert record["license"] == SOURCE.license
        assert record["speaker"] == "SPEAKER"
        assert record["conversation_id"] == 0
        assert record["turn_id"] == 0
        assert reader.kv(0).dtype == np.uint16


def test_manifest_hashes_every_non_manifest_file(built_v2_dataset):
    manifest = json.loads(
        (built_v2_dataset / "manifest.json").read_text(encoding="utf-8")
    )
    actual_files = {
        path.relative_to(built_v2_dataset).as_posix()
        for path in built_v2_dataset.rglob("*")
        if (
            path.is_file()
            and path.relative_to(built_v2_dataset) != Path("manifest.json")
        )
    }

    assert "tokenizer/manifest.json" in actual_files
    assert set(manifest["file_hashes"]) == actual_files
    for relative_path, expected_hash in manifest["file_hashes"].items():
        assert sha256_file(built_v2_dataset / relative_path) == expected_hash


def test_hash_and_dataset_id_are_content_canonical(
    built_v2_dataset,
    tmp_path,
):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"abc\x00def")

    assert sha256_file(payload, chunk_size=2) == (
        "516a5e926ce20c5f4d80f00e1a01abdf14986def6588d6abeed9fce090bc660c"
    )
    manifest = read_manifest(built_v2_dataset)
    trace = load_requests_trace(built_v2_dataset)
    trace_arrays = {
        "positions": trace.positions,
        "scores": trace.scores,
        "reuse_age": trace.reuse_age,
        "query_positions": trace.query_positions,
        "history_positions": trace.history_positions,
        "history_query_positions": trace.history_query_positions,
    }
    tokens = np.load(built_v2_dataset / "tokens.npy", allow_pickle=False)
    token_index = np.load(
        built_v2_dataset / "token_index.npy",
        allow_pickle=False,
    )
    corpus = (built_v2_dataset / "corpus.txt").read_text(encoding="utf-8")
    segments = read_segments(built_v2_dataset)
    generation = canonical_generation_parameters(
        DatasetPreset(**manifest["preset"]),
        glm52_dsa_profile(),
        numpy_version=manifest["kv"]["numpy_version"],
    )

    def identity(
        *,
        changed_tokens=tokens,
        changed_token_index=token_index,
        changed_trace_arrays=trace_arrays,
        changed_corpus=corpus,
        changed_segments=segments,
        changed_generation=generation,
    ):
        digests = canonical_content_digests(
            corpus=changed_corpus,
            segments=changed_segments,
            tokens=changed_tokens,
            token_index=changed_token_index,
            trace_arrays=changed_trace_arrays,
        )
        return canonical_dataset_id(
            preset=manifest["preset"],
            profile=manifest["model"],
            sources=manifest["sources"],
            tokenizer={
                "model_id": manifest["tokenizer"]["model_id"],
                "revision": manifest["tokenizer"]["revision"],
                "vocab_size": manifest["model"]["vocab_size"],
            },
            generation=changed_generation,
            content_digests=digests,
        )

    baseline = identity()
    assert baseline == identity()
    assert len(baseline) == 64

    changed_tokens = np.array(tokens, copy=True)
    changed_tokens[0] += np.uint32(1)
    assert identity(changed_tokens=changed_tokens) != baseline

    changed_index = np.array(token_index, copy=True)
    changed_index[0]["segment_id"] += np.int32(1)
    assert identity(changed_token_index=changed_index) != baseline

    for name, values in trace_arrays.items():
        changed_arrays = dict(trace_arrays)
        changed = np.array(values, copy=True)
        changed.flat[0] = changed.flat[0] + 1
        changed_arrays[name] = changed
        assert identity(changed_trace_arrays=changed_arrays) != baseline

    changed_segments = copy.deepcopy(segments)
    changed_segments[0]["speaker"] = "CHANGED"
    assert identity(changed_segments=changed_segments) != baseline

    changed_generation = copy.deepcopy(generation)
    changed_generation["source_allocation"]["algorithm"] += "-changed"
    assert identity(changed_generation=changed_generation) != baseline

    changed_numpy = copy.deepcopy(generation)
    changed_numpy["kv"]["numpy_version"] += ".changed"
    assert identity(changed_generation=changed_numpy) != baseline


def test_v2_reader_recomputes_content_bound_id_from_loaded_arrays(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    tokens_path = output / "tokens.npy"
    token_index_path = output / "token_index.npy"
    tokens = np.array(np.load(tokens_path, allow_pickle=False), copy=True)
    token_index = np.array(
        np.load(token_index_path, allow_pickle=False),
        copy=True,
    )
    tokens[0] += np.uint32(1)
    token_index[0]["token_id"] = tokens[0]
    np.save(tokens_path, tokens, allow_pickle=False)
    np.save(token_index_path, token_index, allow_pickle=False)
    refresh_file_hash(output, "tokens.npy")
    refresh_file_hash(output, "token_index.npy")

    with pytest.raises(ValueError, match="content digests|dataset_id mismatch"):
        DatasetReader(output)


def test_v2_reader_rejects_multibyte_kv_tail(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    with (output / "kv_cache.bf16").open("ab") as handle:
        handle.write(b"\x00\x01\x02")
    refresh_file_hash(output, "kv_cache.bf16")

    with pytest.raises(ValueError, match="kv_cache size"):
        DatasetReader(output)


def test_v2_reader_rejects_future_topk_position(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    requests_path = output / "requests.npz"
    with np.load(requests_path, allow_pickle=False) as request:
        positions = np.array(request["positions"], copy=True)
        positions[0, 0] = int(request["query_positions"][0])
    rewrite_requests(requests_path, positions=positions)
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match="causal"):
        DatasetReader(output)


def test_v2_reader_rejects_future_history_position(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    requests_path = output / "requests.npz"
    with np.load(requests_path, allow_pickle=False) as request:
        positions = np.array(request["history_positions"], copy=True)
        positions[0, 0] = int(request["history_query_positions"][0])
    rewrite_requests(requests_path, history_positions=positions)
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match="history.*causal"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "mutation", "error"),
    [
        (
            "query_positions",
            lambda values, seq_len: values.__setitem__(0, seq_len),
            "query positions range",
        ),
        (
            "history_query_positions",
            lambda values, seq_len: values.__setitem__(0, -1),
            "history query positions range",
        ),
        (
            "query_positions",
            lambda values, seq_len: values.__setitem__(1, values[1] + 1),
            "query_positions must be contiguous",
        ),
        (
            "history_query_positions",
            lambda values, seq_len: values.__setitem__(1, values[1] + 1),
            "history_query_positions must be contiguous",
        ),
        (
            "history_query_positions",
            lambda values, seq_len: values.__isub__(1),
            "query ranges must be bridged",
        ),
    ],
)
def test_v2_reader_independently_validates_query_ranges(
    built_v2_dataset,
    tmp_path,
    field,
    mutation,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    requests_path = output / "requests.npz"
    with np.load(requests_path, allow_pickle=False) as request:
        values = np.array(request[field], copy=True)
    mutation(values, read_manifest(output)["preset"]["seq_len"])
    rewrite_requests(requests_path, **{field: values})
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_requires_exact_six_request_keys(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    requests_path = output / "requests.npz"
    with np.load(requests_path, allow_pickle=False) as request:
        arrays = {
            name: np.array(request[name], copy=True)
            for name in request.files
            if name != "reuse_age"
        }
    arrays["unexpected"] = np.zeros(1, dtype=np.int8)
    np.savez_compressed(requests_path, **arrays)
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match="requests.npz keys"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("scores", lambda value: value.astype(np.float64), "scores dtype"),
        ("reuse_age", lambda value: value[:, :-1], "reuse_age shape"),
        (
            "history_query_positions",
            lambda value: value.astype(np.int64),
            "history_query_positions dtype",
        ),
    ],
)
def test_v2_reader_rejects_invalid_request_arrays(
    built_v2_dataset,
    tmp_path,
    field,
    replacement,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    requests_path = output / "requests.npz"
    with np.load(requests_path, allow_pickle=False) as request:
        invalid = replacement(np.array(request[field], copy=True))
    rewrite_requests(requests_path, **{field: invalid})
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("segment_id", 9999, "segment_id"),
        ("char_start", -1, "global character offsets"),
        ("char_end", 999999, "global character offsets"),
    ],
)
def test_v2_reader_rejects_invalid_token_index_linkage(
    built_v2_dataset,
    tmp_path,
    field,
    value,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    token_index_path = output / "token_index.npy"
    token_index = np.load(token_index_path, allow_pickle=False)
    modified = np.array(token_index, copy=True)
    modified[0][field] = value
    np.save(token_index_path, modified, allow_pickle=False)
    refresh_file_hash(output, "token_index.npy")

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_rejects_kv_bit_flip_before_mmap(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    kv_path = output / "kv_cache.bf16"
    with kv_path.open("r+b") as handle:
        handle.seek(17)
        original = handle.read(1)
        handle.seek(17)
        handle.write(bytes([original[0] ^ 0x80]))

    with pytest.raises(ValueError, match=r"file hash mismatch.*kv_cache\.bf16"):
        DatasetReader(output)


def test_v2_reader_rejects_non_finite_bf16_after_hash_refresh(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    kv_path = output / "kv_cache.bf16"
    mmap = np.memmap(kv_path, dtype=np.uint16, mode="r+", shape=(2048, 576))
    mmap[0, 0] = np.uint16(0x7FC0)
    mmap.flush()
    del mmap
    refresh_file_hash(output, "kv_cache.bf16")

    with pytest.raises(ValueError, match="BF16 KV contains 1 non-finite"):
        DatasetReader(output)


def test_builder_rejects_non_finite_bf16_before_activation(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    real_create = glm52_dataset.create_kv_memmap

    def create_with_nan(path, *args, **kwargs):
        real_create(path, *args, **kwargs)
        with Path(path).open("r+b") as handle:
            handle.write(np.uint16(0x7FC0).tobytes())

    monkeypatch.setattr(glm52_dataset, "create_kv_memmap", create_with_nan)
    output = tmp_path / "dataset"

    with pytest.raises(ValueError, match="BF16 KV contains 1 non-finite"):
        build_fixture(output)

    assert not os.path.lexists(output)
    assert not list(tmp_path.glob(".dataset.building-*"))


def test_v2_reader_rejects_synchronized_tokens_and_index_tamper(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    tokens_path = output / "tokens.npy"
    index_path = output / "token_index.npy"
    tokens = np.load(tokens_path, allow_pickle=False)
    index = np.load(index_path, allow_pickle=False)
    changed_tokens = np.array(tokens, copy=True)
    changed_index = np.array(index, copy=True)
    changed_tokens[0] += np.uint32(1)
    changed_index[0]["token_id"] = changed_tokens[0]
    np.save(tokens_path, changed_tokens, allow_pickle=False)
    np.save(index_path, changed_index, allow_pickle=False)

    with pytest.raises(ValueError, match=r"file hash mismatch.*token"):
        DatasetReader(output)


def test_v2_reader_rejects_tokenizer_snapshot_bit_flip(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    tokenizer_file = output / "tokenizer" / "manifest.json"
    tokenizer_file.write_text("tampered", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"file hash mismatch.*tokenizer/manifest\.json",
    ):
        DatasetReader(output)


def test_v2_reader_rejects_unhashed_extra_regular_file(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    (output / "untracked.bin").write_bytes(b"extra")

    with pytest.raises(ValueError, match="file_hashes must exactly match"):
        DatasetReader(output)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/tmp/escape.npy",
        "../escape.npy",
        "nested/../tokens.npy",
        "C:/escape.npy",
    ],
)
def test_v2_reader_rejects_unsafe_manifest_role_paths(
    built_v2_dataset,
    tmp_path,
    unsafe_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["files"]["tokens"] = unsafe_path
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="safe canonical relative path"):
        DatasetReader(output)


def test_v2_reader_rejects_duplicate_manifest_role_paths(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["files"]["token_index"] = manifest["files"]["tokens"]
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="files role paths must be unique"):
        DatasetReader(output)


def test_v2_reader_requires_file_roles_to_reference_hashed_artifacts(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["files"]["corpus"] = "not-hashed.txt"
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="files role path must be hashed"):
        DatasetReader(output)


def test_v2_reader_cross_checks_tokenizer_snapshot_role(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["tokenizer"]["snapshot"] = "other-tokenizer"
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="tokenizer snapshot"):
        DatasetReader(output)


def test_v2_reader_rejects_symlink_in_persistent_tree(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    external = tmp_path / "external.json"
    external.write_text("{}", encoding="utf-8")
    tokenizer_file = output / "tokenizer" / "manifest.json"
    tokenizer_file.unlink()
    tokenizer_file.symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        DatasetReader(output)


def test_v2_reader_rejects_junction_dataset_root_before_hashing(
    built_v2_dataset,
    tmp_path,
    monkeypatch,
):
    import kvbuffer.dataset as dataset_module

    output = mutable_dataset(built_v2_dataset, tmp_path)
    hash_calls = []
    manifest_reads = []
    real_read_text = Path.read_text

    def record_manifest_read(path, *args, **kwargs):
        if path == output / "manifest.json":
            manifest_reads.append(path)
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(
        dataset_module,
        "_path_is_junction",
        lambda path: Path(path) == output,
        raising=False,
    )
    monkeypatch.setattr(
        dataset_module,
        "sha256_file",
        lambda path: hash_calls.append(Path(path)),
    )
    monkeypatch.setattr(Path, "read_text", record_manifest_read)

    with pytest.raises(ValueError, match="junction"):
        DatasetReader(output)

    assert manifest_reads == []
    assert hash_calls == []


def test_v2_reader_rejects_recursive_junction_entry_before_hashing(
    built_v2_dataset,
    tmp_path,
    monkeypatch,
):
    import kvbuffer.dataset as dataset_module

    output = mutable_dataset(built_v2_dataset, tmp_path)
    junction_path = output / "tokenizer" / "manifest.json"
    hash_calls = []
    monkeypatch.setattr(
        dataset_module,
        "_path_is_junction",
        lambda path: False,
        raising=False,
    )
    monkeypatch.setattr(
        dataset_module,
        "_entry_is_junction",
        lambda entry: Path(entry.path) == junction_path,
        raising=False,
    )
    monkeypatch.setattr(
        dataset_module,
        "sha256_file",
        lambda path: hash_calls.append(Path(path)),
    )

    with pytest.raises(ValueError, match="junction"):
        DatasetReader(output)

    assert hash_calls == []


def test_v2_reader_rejects_tokenizer_snapshot_junction_before_hashing(
    built_v2_dataset,
    tmp_path,
    monkeypatch,
):
    import kvbuffer.dataset as dataset_module

    output = mutable_dataset(built_v2_dataset, tmp_path)
    snapshot = output / "tokenizer"
    hash_calls = []
    monkeypatch.setattr(
        dataset_module,
        "_path_is_junction",
        lambda path: Path(path) == snapshot,
        raising=False,
    )
    monkeypatch.setattr(
        dataset_module,
        "_entry_is_junction",
        lambda entry: False,
        raising=False,
    )
    monkeypatch.setattr(
        dataset_module,
        "sha256_file",
        lambda path: hash_calls.append(Path(path)),
    )

    with pytest.raises(ValueError, match="junction"):
        DatasetReader(output)

    assert hash_calls == []


def test_builder_rejects_tokenizer_junction_before_hashing(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    hash_calls = []

    def record_hash(path):
        hash_calls.append(Path(path))
        return sha256_file(Path(path))

    monkeypatch.setattr(
        glm52_dataset,
        "_path_is_junction",
        lambda path: Path(path).name == "tokenizer",
        raising=False,
    )
    monkeypatch.setattr(
        glm52_dataset,
        "_entry_is_junction",
        lambda entry: Path(entry.path).name == "tokenizer",
        raising=False,
    )
    monkeypatch.setattr(glm52_dataset, "sha256_file", record_hash)

    with pytest.raises(ValueError, match="junction"):
        build_fixture(output)

    assert hash_calls == []
    assert not os.path.lexists(output)
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_v2_reader_rejects_manifest_dataset_id_tamper(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["dataset_id"] = "0" * 64
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="dataset_id mismatch"):
        DatasetReader(output)


def test_v2_reader_rejects_manifest_hash_set_tamper(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["file_hashes"].pop("corpus.txt")
    manifest["file_hashes"]["missing.bin"] = "0" * 64
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="file_hashes must exactly match"):
        DatasetReader(output)


def test_v2_reader_rejects_trace_manifest_tamper(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["trace"]["target_counts"][0] += 1
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="trace targets"):
        DatasetReader(output)


def test_v2_reader_rejects_overlap_report_identity_tamper(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    report_path = output / "overlap_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["dataset_id"] = "f" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")
    refresh_file_hash(output, "overlap_report.json")

    with pytest.raises(ValueError, match="overlap report dataset_id"):
        DatasetReader(output)


def test_v2_reader_cross_checks_report_against_trace_targets(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    report_path = output / "overlap_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["windows"][0]["target_count"] += 1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    manifest = read_manifest(output)
    manifest["file_hashes"]["overlap_report.json"] = sha256_file(report_path)
    manifest["overlap_summary"] = report
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="overlap report trace targets"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("name", "", "name must be a non-empty string"),
        ("seq_len", 0, "seq_len must be positive"),
        ("topk", 0, "topk must be positive"),
        ("decode_steps", 0, "decode_steps must be positive"),
        ("history_steps", 9, "history_steps must equal 10"),
        ("buffer_size", 0, "buffer_size must be positive"),
        ("buffer_size", 63, "buffer_size must be at least topk"),
        ("seed", -1, "seed must be non-negative"),
        (
            "first_query_position",
            73,
            "query range cannot provide a causal topk history",
        ),
        (
            "first_query_position",
            2040,
            "formal query range exceeds seq_len",
        ),
    ],
)
def test_v2_reader_rejects_coordinated_invalid_preset_before_array_load(
    built_v2_dataset,
    tmp_path,
    monkeypatch,
    field,
    value,
    error,
):
    import kvbuffer.dataset as dataset_module

    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["preset"][field] = value
    synchronize_manifest_identity(output, manifest)

    def forbid_array_load(*args, **kwargs):
        raise AssertionError("NumPy arrays loaded before preset validation")

    monkeypatch.setattr(dataset_module.np, "load", forbid_array_load)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("name", "", "name must be a non-empty string"),
        ("buffer_size", 63, "buffer_size must be at least topk"),
    ],
)
def test_builder_uses_full_preset_semantics(tmp_path, field, value, error):
    segments, tokenizer, preset, profile = make_build_inputs()
    invalid_preset = dataclasses.replace(preset, **{field: value})

    with pytest.raises(ValueError, match=error):
        build_glm52_dataset(
            tmp_path / field,
            segments=segments,
            tokenizer=tokenizer,
            preset=invalid_preset,
            profile=profile,
        )


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            lambda report: report.update(ok=False),
            "overlap report ok must be true",
        ),
        (
            lambda report: report.update(causal_violation_count=1),
            "causal_violation_count=1",
        ),
    ],
)
def test_v2_reader_rejects_coordinated_invalid_overlap_report(
    built_v2_dataset,
    tmp_path,
    mutation,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    report = read_manifest(output)["overlap_summary"]
    mutation(report)
    write_coordinated_report(output, report)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_rejects_duplicate_positions_after_requests_hash_refresh(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    trace = load_requests_trace(output)
    positions = np.array(trace.positions, copy=True)
    positions[0, 1] = positions[0, 0]
    rewrite_requests(output / "requests.npz", positions=positions)
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match="duplicate_count"):
        DatasetReader(output)


def test_v2_reader_rejects_reuse_age_mismatch_after_requests_hash_refresh(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    trace = load_requests_trace(output)
    reuse_age = np.array(trace.reuse_age, copy=True)
    reuse_age[0, 0] = 0 if reuse_age[0, 0] else 1
    rewrite_requests(output / "requests.npz", reuse_age=reuse_age)
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(ValueError, match="reuse_age_mismatch_count"):
        DatasetReader(output)


def test_v2_reader_rejects_window_age_quota_mutation_after_requests_hash_refresh(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    trace = load_requests_trace(output)
    positions = np.array(trace.positions, copy=True)
    reuse_age = np.array(trace.reuse_age, copy=True)
    used = set(int(value) for value in positions[0])
    used.update(int(value) for value in trace.history_positions.reshape(-1))
    replacement = next(
        value
        for value in range(int(trace.history_query_positions[0]))
        if value not in used
    )
    column = int(np.flatnonzero(reuse_age[0] > 0)[0])
    positions[0, column] = replacement
    reuse_age[0, column] = 0
    rewrite_requests(
        output / "requests.npz",
        positions=positions,
        reuse_age=reuse_age,
    )
    refresh_file_hash(output, "requests.npz")

    with pytest.raises(
        ValueError,
        match="(window_mismatch_count|age_quota_mismatch_count)",
    ):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            lambda baseline: baseline.update(
                total_requests=float(baseline["total_requests"])
            ),
            "total_requests must be an integer",
        ),
        (
            lambda baseline: baseline.update(hits=baseline["hits"] + 1),
            r"hits \+ misses",
        ),
        (
            lambda baseline: baseline.update(hit_rate=baseline["hit_rate"] + 0.1),
            "hit_rate",
        ),
        (
            lambda baseline: baseline.update(
                estimated_ddr_bytes=baseline["estimated_ddr_bytes"] + 1
            ),
            "estimated_ddr_bytes",
        ),
        (
            lambda baseline: baseline.update(
                unique_positions_requested=baseline["total_requests"] + 1
            ),
            "unique_positions_requested",
        ),
        (
            lambda baseline: baseline.update(
                mean_misses_per_step=baseline["mean_misses_per_step"] + 1.0
            ),
            "mean_misses_per_step",
        ),
    ],
)
def test_v2_reader_rejects_coordinated_invalid_lru_baseline(
    built_v2_dataset,
    tmp_path,
    mutation,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    report = read_manifest(output)["overlap_summary"]
    mutation(report["baseline_lru"])
    write_coordinated_report(output, report)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_rejects_forged_lru_baseline_for_real_requests(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    report = read_manifest(output)["overlap_summary"]
    total_requests = report["baseline_lru"]["total_requests"]
    report["baseline_lru"] = {
        "total_requests": total_requests,
        "hits": total_requests,
        "misses": 0,
        "hit_rate": 1.0,
        "ddr_loads": 0,
        "evictions": 999,
        "unique_positions_requested": 0,
        "estimated_ddr_bytes": 0,
        "mean_misses_per_step": 0.0,
        "misses_per_step_p50": 0.0,
        "misses_per_step_p95": 0.0,
        "misses_per_step_p99": 0.0,
        "latency_proxy": 0.0,
    }
    write_coordinated_report(output, report)

    with pytest.raises(ValueError, match="baseline_lru"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            lambda segments, corpus: segments[0].update(
                corpus_char_start=1,
                text=corpus[1:segments[0]["corpus_char_end"]],
            ),
            "contiguous partition",
        ),
        (
            lambda segments, corpus: segments[1].update(
                corpus_char_start=segments[0]["corpus_char_end"] + 1,
                text=corpus[
                    segments[0]["corpus_char_end"] + 1:
                    segments[1]["corpus_char_end"]
                ],
            ),
            "contiguous partition",
        ),
        (
            lambda segments, corpus: segments[1].update(
                corpus_char_start=segments[0]["corpus_char_end"] - 1,
                text=corpus[
                    segments[0]["corpus_char_end"] - 1:
                    segments[1]["corpus_char_end"]
                ],
            ),
            "contiguous partition",
        ),
        (
            lambda segments, corpus: segments[-1].update(
                corpus_char_end=len(corpus) - 1,
                text=corpus[
                    segments[-1]["corpus_char_start"]:len(corpus) - 1
                ],
            ),
            "cover corpus",
        ),
    ],
    ids=["nonzero-start", "gap", "overlap", "short-final-range"],
)
def test_v2_reader_requires_contiguous_segment_partition(
    built_v2_dataset,
    tmp_path,
    mutation,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    segments = read_segments(output)
    corpus = (output / "corpus.txt").read_text(encoding="utf-8")
    mutation(segments, corpus)
    write_segments(output, segments)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("segment_id", True),
        ("source_id", 123),
        ("source_title", 123),
        ("ebook_id", "1"),
        ("author", 123),
        ("url", 123),
        ("license", 123),
        ("conversation_id", "0"),
        ("turn_id", "0"),
        ("speaker", 123),
        ("corpus_char_start", True),
        ("corpus_char_end", 1.5),
        ("text", 123),
    ],
)
def test_v2_reader_requires_typed_segment_fields(
    built_v2_dataset,
    tmp_path,
    field,
    value,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    segments = read_segments(output)
    segments[0][field] = value
    write_segments(output, segments)

    with pytest.raises(ValueError, match=field):
        DatasetReader(output)


def test_v2_reader_requires_all_source_metadata_fields(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    segments = read_segments(output)
    segments[0].pop("license")
    write_segments(output, segments)

    with pytest.raises(ValueError, match="license"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("key", "replacement", "error"),
    [
        ("trace", None, "trace must be an object"),
        ("file_hashes", [], "file_hashes must be an object"),
        ("tokenization", [], "tokenization must be an object"),
    ],
)
def test_v2_reader_validates_manifest_types_before_loading(
    built_v2_dataset,
    tmp_path,
    key,
    replacement,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest[key] = replacement
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_requires_root_manifest_object(built_v2_dataset, tmp_path):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    (output / "manifest.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="manifest must be an object"):
        DatasetReader(output)


def test_v2_reader_cross_checks_tokenization_policy(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["tokenization"]["add_special_tokens"] = True
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="tokenization policy"):
        DatasetReader(output)


def test_v2_reader_rejects_noncanonical_tokenizer_identity(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["tokenizer"]["model_id"] = "fake"
    manifest["tokenizer"]["revision"] = "r1"
    synchronize_manifest_identity(output, manifest)

    with pytest.raises(ValueError, match="canonical GLM-5.2 tokenizer"):
        DatasetReader(output)


def test_v2_reader_rejects_noncanonical_source_order(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["sources"][0], manifest["sources"][1] = (
        manifest["sources"][1],
        manifest["sources"][0],
    )
    synchronize_manifest_identity(output, manifest)

    with pytest.raises(ValueError, match="canonical source"):
        DatasetReader(output)


def test_v2_reader_rejects_source_metadata_mismatch(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    segments = read_segments(output)
    segments[0]["author"] = "Forged Author"
    write_segments(output, segments)

    with pytest.raises(ValueError, match="segment metadata.*manifest source"):
        DatasetReader(output)


def test_v2_reader_rejects_noncontiguous_source_blocks(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    segments = read_segments(output)
    first_source = manifest["sources"][0]["source_id"]
    index = next(
        item_index
        for item_index, segment in enumerate(segments[1:], start=1)
        if segment["source_id"] == first_source
    )
    second_source = manifest["sources"][1]
    segments[index].update(
        source_id=second_source["source_id"],
        source_title=second_source["title"],
        ebook_id=second_source["ebook_id"],
        author=second_source["author"],
        url=second_source["url"],
        license=second_source["license"],
        conversation_id=1,
        turn_id=10_000,
    )
    write_segments(output, segments)

    with pytest.raises(ValueError, match="one contiguous block"):
        DatasetReader(output)


@pytest.mark.parametrize(
    ("turn_value", "error"),
    [
        (0, "source/conversation/turn identity"),
        (-1, "turn_id values must be strictly increasing"),
    ],
)
def test_v2_reader_rejects_invalid_turn_identity(
    built_v2_dataset,
    tmp_path,
    turn_value,
    error,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    segments = read_segments(output)
    assert segments[0]["source_id"] == segments[1]["source_id"]
    segments[1]["turn_id"] = turn_value
    write_segments(output, segments)

    with pytest.raises(ValueError, match=error):
        DatasetReader(output)


def test_v2_reader_rejects_token_id_outside_canonical_vocab(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    tokens_path = output / "tokens.npy"
    index_path = output / "token_index.npy"
    tokens = np.array(np.load(tokens_path, allow_pickle=False), copy=True)
    token_index = np.array(np.load(index_path, allow_pickle=False), copy=True)
    tokens[0] = np.uint32(154_880)
    token_index[0]["token_id"] = tokens[0]
    np.save(tokens_path, tokens, allow_pickle=False)
    np.save(index_path, token_index, allow_pickle=False)
    refresh_file_hash(output, "tokens.npy")
    refresh_file_hash(output, "token_index.npy")

    with pytest.raises(ValueError, match="canonical vocab"):
        DatasetReader(output)


def test_v2_reader_rejects_noncanonical_glm_profile(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["model"]["kv_lora_rank"] = 511
    manifest["model"]["kv_width"] = 575
    manifest["kv"]["shape"][1] = 575
    manifest["kv"]["row_bytes"] = 1150
    manifest["kv"]["file_bytes"] = manifest["preset"]["seq_len"] * 1150
    write_manifest(output, manifest)

    with pytest.raises(ValueError, match="canonical GLM-5.2 profile"):
        DatasetReader(output)


def test_builder_report_and_baseline_use_reloaded_requests_trace(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    segments, tokenizer, preset, profile = make_build_inputs()
    original_generate = glm52_dataset.generate_overlap_trace
    original_savez = glm52_dataset.np.savez_compressed
    generated: dict[str, OverlapTrace] = {}

    def divergent_generate(*args, **kwargs):
        original_trace = original_generate(*args, **kwargs)
        original_baseline = simulate_trace(
            positions=original_trace.positions,
            buffer_size=preset.buffer_size,
            policy_name="lru",
            kv_bytes_per_token=1152,
            seed=preset.seed,
        )
        for offset in range(1, 50):
            alternate_kwargs = dict(kwargs)
            alternate_kwargs["seed"] = int(kwargs["seed"]) + offset
            alternate_trace = original_generate(*args, **alternate_kwargs)
            alternate_baseline = simulate_trace(
                positions=alternate_trace.positions,
                buffer_size=preset.buffer_size,
                policy_name="lru",
                kv_bytes_per_token=1152,
                seed=preset.seed,
            )
            if (
                not np.array_equal(alternate_trace.positions, original_trace.positions)
                and alternate_baseline != original_baseline
            ):
                generated["original"] = original_trace
                generated["alternate"] = alternate_trace
                generated["original_baseline"] = original_baseline
                return original_trace
        raise AssertionError("could not generate a distinct legal alternate trace")

    def save_alternate_requests(path, *args, **kwargs):
        if Path(path).name == "requests.npz":
            trace = generated["alternate"]
            return original_savez(
                path,
                positions=trace.positions,
                scores=trace.scores,
                reuse_age=trace.reuse_age,
                query_positions=trace.query_positions,
                history_positions=trace.history_positions,
                history_query_positions=trace.history_query_positions,
            )
        return original_savez(path, *args, **kwargs)

    monkeypatch.setattr(glm52_dataset, "generate_overlap_trace", divergent_generate)
    monkeypatch.setattr(glm52_dataset.np, "savez_compressed", save_alternate_requests)

    output = tmp_path / "dataset"
    build_glm52_dataset(
        output,
        segments=segments,
        tokenizer=tokenizer,
        preset=preset,
        profile=profile,
        source_records=canonical_source_records(),
    )

    persisted_trace = load_requests_trace(output)
    manifest = read_manifest(output)
    report = manifest["overlap_summary"]
    targets = OverlapTargets.from_ratios(preset.topk, DEFAULT_OVERLAP_RATIOS)
    recomputed_report = analyze_overlap_trace(
        persisted_trace,
        targets,
        seq_len=preset.seq_len,
    )
    expected_baseline = simulate_trace(
        positions=persisted_trace.positions,
        buffer_size=preset.buffer_size,
        policy_name="lru",
        kv_bytes_per_token=1152,
        seed=preset.seed,
    )

    assert np.array_equal(persisted_trace.positions, generated["alternate"].positions)
    assert not np.array_equal(
        persisted_trace.positions,
        generated["original"].positions,
    )
    for key, value in recomputed_report.items():
        assert report[key] == value
    assert report["baseline_lru"] == expected_baseline
    assert report["baseline_lru"] != generated["original_baseline"]


def test_builder_rejects_nonempty_output_without_force(tmp_path):
    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError, match="non-empty"):
        build_fixture(output)

    assert marker.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_non_force_rejects_target_created_during_build(tmp_path, monkeypatch):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    real_verify = glm52_dataset._verify_staged_dataset

    def create_concurrent_target(*args, **kwargs):
        real_verify(*args, **kwargs)
        if output.exists():
            output.rmdir()
        output.mkdir()
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")

    monkeypatch.setattr(
        glm52_dataset,
        "_verify_staged_dataset",
        create_concurrent_target,
    )

    with pytest.raises(FileExistsError, match="changed during build"):
        build_fixture(output)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert not (output / "manifest.json").exists()
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_non_force_rejects_concurrent_write_to_initial_empty_target(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    initial_identity = (output.stat().st_dev, output.stat().st_ino)
    real_verify = glm52_dataset._verify_staged_dataset

    def write_concurrent_file(*args, **kwargs):
        real_verify(*args, **kwargs)
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")

    monkeypatch.setattr(
        glm52_dataset,
        "_verify_staged_dataset",
        write_concurrent_file,
    )

    with pytest.raises(FileExistsError, match="changed during build"):
        build_fixture(output)

    assert (output.stat().st_dev, output.stat().st_ino) == initial_identity
    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert not (output / "manifest.json").exists()
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_non_force_restore_failure_preserves_staged_and_moved_target(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    real_verify = glm52_dataset._verify_staged_dataset
    real_rename_no_replace = glm52_dataset._atomic_directory._rename_no_replace

    def write_concurrent_file(*args, **kwargs):
        real_verify(*args, **kwargs)
        output.mkdir(exist_ok=True)
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")

    def fail_original_restore(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name == "original" and destination_path == output:
            raise OSError("injected restore failure")
        return real_rename_no_replace(source, destination)

    monkeypatch.setattr(
        glm52_dataset,
        "_verify_staged_dataset",
        write_concurrent_file,
    )
    monkeypatch.setattr(
        glm52_dataset._atomic_directory,
        "_rename_no_replace",
        fail_original_restore,
    )

    with pytest.raises(RuntimeError, match=r"recovery failed.*building-.*original"):
        build_fixture(output)

    assert not output.exists()
    staged = list(tmp_path.glob(".dataset.building-*"))
    holders = list(tmp_path.glob(".dataset.backup-*"))
    assert len(staged) == 1
    assert len(holders) == 1
    with DatasetReader(staged[0]) as reader:
        assert reader.schema_version == 2
    assert (
        holders[0] / "original" / "concurrent.txt"
    ).read_text(encoding="utf-8") == "keep me"


def test_non_force_verification_failure_restores_initial_empty_target(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    initial_identity = (output.stat().st_dev, output.stat().st_ino)
    real_is_empty = glm52_dataset._directory_is_empty

    def fail_moved_target_verification(path):
        path = Path(path)
        if path.name == "original":
            raise OSError("injected identity verification failure")
        return real_is_empty(path)

    monkeypatch.setattr(
        glm52_dataset,
        "_directory_is_empty",
        fail_moved_target_verification,
    )

    with pytest.raises(FileExistsError, match="verification failed.*restored"):
        build_fixture(output)

    assert output.is_dir()
    assert (output.stat().st_dev, output.stat().st_ino) == initial_identity
    assert not any(output.iterdir())
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_non_force_preserves_recreated_output_after_original_move(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    real_replace = os.replace

    def recreate_output_after_move(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        result = real_replace(source, destination)
        if source_path == output and destination_path.name == "original":
            output.mkdir()
            (output / "concurrent.txt").write_text("keep me", encoding="utf-8")
        return result

    monkeypatch.setattr(
        glm52_dataset.os,
        "replace",
        recreate_output_after_move,
    )

    with pytest.raises(RuntimeError, match=r"recovery failed.*building-.*original"):
        build_fixture(output)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    staged = list(tmp_path.glob(".dataset.building-*"))
    holders = list(tmp_path.glob(".dataset.backup-*"))
    assert len(staged) == 1
    assert len(holders) == 1
    with DatasetReader(staged[0]) as reader:
        assert reader.schema_version == 2
    assert (holders[0] / "original").is_dir()
    assert not any((holders[0] / "original").iterdir())


def test_non_force_build_failure_releases_owned_reservation(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"

    def fail_corpus_build(*args, **kwargs):
        raise ValueError("injected corpus build failure")

    monkeypatch.setattr(
        glm52_dataset,
        "build_tokenized_corpus",
        fail_corpus_build,
    )

    with pytest.raises(ValueError, match="injected corpus build failure"):
        build_fixture(output)

    assert not os.path.lexists(output)
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_non_force_build_failure_keeps_concurrent_reservation_data(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"

    def fail_after_concurrent_write(*args, **kwargs):
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")
        raise ValueError("injected corpus build failure")

    monkeypatch.setattr(
        glm52_dataset,
        "build_tokenized_corpus",
        fail_after_concurrent_write,
    )

    with pytest.raises(ValueError, match="injected corpus build failure"):
        build_fixture(output)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_force_moves_output_to_nonexistent_holder_child(tmp_path, monkeypatch):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    (output / "old.txt").write_text("original", encoding="utf-8")
    real_replace = os.replace
    destination_states = []

    def assert_directory_destination_absent(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path == output:
            destination_states.append(os.path.lexists(destination_path))
        return real_replace(source, destination)

    monkeypatch.setattr(
        glm52_dataset.os,
        "replace",
        assert_directory_destination_absent,
    )

    build_fixture(output, force=True)

    assert destination_states == [False]
    with DatasetReader(output) as reader:
        assert reader.schema_version == 2


def test_force_replaces_existing_output_and_removes_backup(tmp_path):
    output = tmp_path / "dataset"
    output.mkdir()
    (output / "old.txt").write_text("original", encoding="utf-8")

    manifest = build_fixture(output, force=True)

    assert manifest["schema_version"] == 2
    assert not (output / "old.txt").exists()
    assert (output / "manifest.json").exists()
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_force_builder_rejects_concurrent_target_replacement(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    (output / "old.txt").write_text("original", encoding="utf-8")
    real_verify = glm52_dataset._verify_staged_dataset

    def replace_target_after_build(*args, **kwargs):
        real_verify(*args, **kwargs)
        shutil.rmtree(output)
        output.mkdir()
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")

    monkeypatch.setattr(
        glm52_dataset,
        "_verify_staged_dataset",
        replace_target_after_build,
    )

    with pytest.raises(FileExistsError, match="changed during build"):
        build_fixture(output, force=True)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert not (output / "manifest.json").exists()
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_force_activation_failure_rolls_back_existing_output(tmp_path, monkeypatch):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    real_rename_no_replace = glm52_dataset._atomic_directory._rename_no_replace

    def fail_new_dataset_activation(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path.name.startswith(".dataset.building-")
            and destination_path == output
        ):
            raise OSError("injected activation failure")
        return real_rename_no_replace(source, destination)

    monkeypatch.setattr(
        glm52_dataset._atomic_directory,
        "_rename_no_replace",
        fail_new_dataset_activation,
    )

    with pytest.raises(OSError, match="injected activation failure"):
        build_fixture(output, force=True)

    assert marker.read_text(encoding="utf-8") == "original"
    assert not (output / "manifest.json").exists()
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_force_backup_partial_cleanup_failure_keeps_new_dataset_active(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    (output / "diagnostic.txt").write_text("old backup", encoding="utf-8")
    real_rmtree = shutil.rmtree

    def partially_remove_backup(path, *args, **kwargs):
        path = Path(path)
        if path.name.startswith(".dataset.backup-"):
            (path / "original" / "keep.txt").unlink()
            raise OSError("injected partial backup cleanup failure")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(glm52_dataset.shutil, "rmtree", partially_remove_backup)

    with pytest.raises(RuntimeError, match="new dataset active"):
        build_fixture(output, force=True)

    with DatasetReader(output) as reader:
        assert reader.schema_version == 2
        assert reader.token_id(0) >= 0
    backups = list(tmp_path.glob(".dataset.backup-*"))
    assert len(backups) == 1
    assert (
        backups[0] / "original" / "diagnostic.txt"
    ).read_text(encoding="utf-8") == "old backup"
    assert not list(tmp_path.glob(".dataset.building-*"))


def test_force_committed_cleanup_never_attempts_output_to_temp_rollback(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    (output / "keep.txt").write_text("original", encoding="utf-8")
    real_replace = os.replace
    real_rmtree = shutil.rmtree
    rollback_attempts = []

    def forbid_old_rollback(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path == output
            and destination_path.name.startswith(".dataset.building-")
        ):
            rollback_attempts.append((source_path, destination_path))
            raise OSError("injected output-to-temp rollback failure")
        return real_replace(source, destination)

    def fail_backup_cleanup(path, *args, **kwargs):
        path = Path(path)
        if path.name.startswith(".dataset.backup-"):
            raise OSError("injected backup cleanup failure")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(glm52_dataset.os, "replace", forbid_old_rollback)
    monkeypatch.setattr(glm52_dataset.shutil, "rmtree", fail_backup_cleanup)

    with pytest.raises(RuntimeError, match="new dataset active"):
        build_fixture(output, force=True)

    assert rollback_attempts == []
    with DatasetReader(output) as reader:
        assert reader.schema_version == 2


def test_force_activation_and_restore_failure_preserve_both_recovery_paths(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original", encoding="utf-8")

    def fail_activation_and_restore(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path.name.startswith(".dataset.building-")
            and destination_path == output
        ):
            raise OSError("injected activation failure")
        if (
            source_path.name == "original"
            and source_path.parent.name.startswith(".dataset.backup-")
            and destination_path == output
        ):
            raise OSError("injected no-replace unavailable")
        raise AssertionError("unexpected no-replace path")

    monkeypatch.setattr(
        glm52_dataset._atomic_directory,
        "_rename_no_replace",
        fail_activation_and_restore,
    )

    with pytest.raises(RuntimeError, match=r"recovery failed.*building-.*backup-"):
        build_fixture(output, force=True)

    assert not output.exists()
    staged = list(tmp_path.glob(".dataset.building-*"))
    backups = list(tmp_path.glob(".dataset.backup-*"))
    assert len(staged) == 1
    assert len(backups) == 1
    with DatasetReader(staged[0]) as reader:
        assert reader.schema_version == 2
    assert (
        backups[0] / "original" / "keep.txt"
    ).read_text(encoding="utf-8") == "original"


def test_force_absent_builder_activation_race_preserves_target_and_staging(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    real_activate = glm52_dataset._atomic_directory.activate_staged_directory
    real_lexists = glm52_dataset._atomic_directory.os.path.lexists
    activation_started = False
    activation_checks = 0

    def activate_with_race(staging, destination, state):
        nonlocal activation_started
        activation_started = True
        return real_activate(staging, destination, state)

    def create_target_after_first_activation_check(path):
        nonlocal activation_checks
        if not activation_started or Path(path) != output:
            return real_lexists(path)
        activation_checks += 1
        result = real_lexists(path)
        if activation_checks == 1:
            assert result is False
            output.mkdir()
            (output / "concurrent.txt").write_text(
                "keep me",
                encoding="utf-8",
            )
        return result

    monkeypatch.setattr(
        glm52_dataset._atomic_directory,
        "activate_staged_directory",
        activate_with_race,
    )
    monkeypatch.setattr(
        glm52_dataset._atomic_directory.os.path,
        "lexists",
        create_target_after_first_activation_check,
    )

    with pytest.raises(FileExistsError, match="recreated during activation"):
        build_fixture(output, force=True)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    staged = list(tmp_path.glob(".dataset.building-*"))
    assert len(staged) == 1
    with DatasetReader(staged[0]) as reader:
        assert reader.schema_version == 2
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_random_internal_paths_ignore_stale_pid_symlinks(tmp_path):
    output = tmp_path / "dataset"
    stale_temp = tmp_path / f".dataset.building-{os.getpid()}"
    stale_backup = tmp_path / f".dataset.backup-{os.getpid()}"
    stale_temp.symlink_to(tmp_path / "missing-temp", target_is_directory=True)
    stale_backup.symlink_to(tmp_path / "missing-backup", target_is_directory=True)

    manifest = build_fixture(output)

    assert manifest["schema_version"] == 2
    with DatasetReader(output) as reader:
        assert reader.schema_version == 2
    assert stale_temp.is_symlink()
    assert stale_backup.is_symlink()


def test_build_exception_cleans_temp_without_touching_existing_target(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.glm52_dataset as glm52_dataset

    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original", encoding="utf-8")

    def fail_validation(_report):
        raise ValueError("injected validation failure")

    monkeypatch.setattr(
        glm52_dataset,
        "assert_valid_overlap_report",
        fail_validation,
    )

    with pytest.raises(ValueError, match="injected validation failure"):
        build_fixture(output, force=True)

    assert marker.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob(".dataset.building-*"))
    assert not list(tmp_path.glob(".dataset.backup-*"))


def test_builder_rejects_non_glm_profile_and_invalid_preset(tmp_path):
    segments, tokenizer, preset, profile = make_build_inputs()

    with pytest.raises(ValueError, match="canonical GLM-5.2 profile"):
        build_glm52_dataset(
            tmp_path / "wrong-profile",
            segments=segments,
            tokenizer=tokenizer,
            preset=preset,
            profile=deepseek_v3_mla_profile(),
        )

    invalid_preset = dataclasses.replace(preset, history_steps=9)
    with pytest.raises(ValueError, match="history_steps"):
        build_glm52_dataset(
            tmp_path / "wrong-preset",
            segments=segments,
            tokenizer=tokenizer,
            preset=invalid_preset,
            profile=profile,
        )

    invalid_profile = dataclasses.replace(profile, kv_lora_rank=511)
    with pytest.raises(ValueError, match="canonical GLM-5.2 profile"):
        build_glm52_dataset(
            tmp_path / "wrong-width",
            segments=segments,
            tokenizer=tokenizer,
            preset=preset,
            profile=invalid_profile,
        )


@pytest.mark.parametrize(
    ("model_id", "revision", "vocab_size"),
    [
        ("fake", glm52_dsa_profile().revision, 154_880),
        (glm52_dsa_profile().name, "r1", 154_880),
        (glm52_dsa_profile().name, glm52_dsa_profile().revision, 1_000),
    ],
)
def test_builder_requires_canonical_tokenizer_identity(
    tmp_path,
    model_id,
    revision,
    vocab_size,
):
    segments, _, preset, profile = make_build_inputs()

    class TokenizerWithVocab(FakeFastTokenizer):
        pass

    tokenizer_implementation = TokenizerWithVocab()
    tokenizer_implementation.vocab_size = vocab_size
    tokenizer = HfTokenizerAdapter(
        tokenizer_implementation,
        model_id,
        revision,
    )

    with pytest.raises(ValueError, match="canonical GLM-5.2 tokenizer"):
        build_glm52_dataset(
            tmp_path / f"tokenizer-{vocab_size}",
            segments=segments,
            tokenizer=tokenizer,
            preset=preset,
            profile=profile,
            source_records=canonical_source_records(),
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda records: records.pop(),
        lambda records: records.reverse(),
        lambda records: records[0].update(title="Forged title"),
    ],
)
def test_builder_requires_complete_canonical_source_records(tmp_path, mutate):
    segments, tokenizer, preset, profile = make_build_inputs()
    records = canonical_source_records()
    mutate(records)

    with pytest.raises(ValueError, match="canonical source"):
        build_glm52_dataset(
            tmp_path / "sources",
            segments=segments,
            tokenizer=tokenizer,
            preset=preset,
            profile=profile,
            source_records=records,
        )


def test_v2_reader_rejects_manifest_source_without_token_provenance(
    built_v2_dataset,
    tmp_path,
):
    output = mutable_dataset(built_v2_dataset, tmp_path)
    manifest = read_manifest(output)
    manifest["sources"].append(
        {
            "source_id": "unreferenced",
            "sha256": "b" * 64,
            "license": SOURCE.license,
        }
    )
    write_manifest(output, manifest)
    synchronize_manifest_identity(output, manifest)

    with pytest.raises(ValueError, match="canonical source"):
        DatasetReader(output)
