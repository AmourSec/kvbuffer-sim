from __future__ import annotations

from dataclasses import fields
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from kvbuffer.bfloat16 import analyze_bf16_finiteness, assert_finite_bf16
from kvbuffer.config import DatasetPreset, ModelProfile, deepseek_v3_mla_profile
from kvbuffer.dataset_integrity import (
    TRACE_ARRAY_NAMES,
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
from kvbuffer.dialogue import DialogueSegment, generate_dialogue_segments, segments_from_source_text
from kvbuffer.glm52_text import V2_TOKEN_INDEX_DTYPE
from kvbuffer.kv import create_kv_memmap, open_kv_memmap
from kvbuffer.overlap_trace import DEFAULT_OVERLAP_RATIOS, OverlapTargets, OverlapTrace
from kvbuffer.simulator import simulate_trace
from kvbuffer.tokenizer import LocalTokenizer
from kvbuffer.trace import generate_access_trace
from kvbuffer.validation import analyze_overlap_trace, assert_valid_overlap_report


TOKEN_INDEX_DTYPE = np.dtype(
    [
        ("position", np.int32),
        ("token_id", np.uint32),
        ("segment_id", np.int32),
        ("conversation_id", np.int32),
        ("turn_id", np.int32),
        ("role", "U16"),
        ("char_start", np.int32),
        ("char_end", np.int32),
    ]
)

def _dataclass_from_dict(cls: type[Any], data: dict[str, Any]) -> Any:
    names = {field.name for field in fields(cls)}
    return cls(**{name: data[name] for name in names if name in data})


def _write_text_jsonl(path: Path, segments: list[DialogueSegment]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for segment in segments:
            handle.write(json.dumps(segment.to_json(), ensure_ascii=False) + "\n")


def _build_tokens_and_index(
    segments: list[DialogueSegment],
    tokenizer: LocalTokenizer,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    tokens: list[int] = []
    rows: list[tuple[int, int, int, int, int, str, int, int]] = []
    segment_id = 0

    while len(tokens) < seq_len:
        segment = segments[segment_id % len(segments)]
        encoded = tokenizer.encode_with_offsets(segment.text + "\n")
        for item in encoded:
            position = len(tokens)
            if position >= seq_len:
                break
            tokens.append(item.token_id)
            rows.append(
                (
                    position,
                    item.token_id,
                    segment_id % len(segments),
                    segment.conversation_id,
                    segment.turn_id,
                    segment.role,
                    item.start,
                    item.end,
                )
            )
        segment_id += 1

    token_array = np.asarray(tokens, dtype=np.uint32)
    token_index = np.asarray(rows, dtype=TOKEN_INDEX_DTYPE)
    return token_array, token_index


def generate_dataset(
    output_dir: str | Path,
    preset: DatasetPreset,
    profile: ModelProfile | None = None,
    source_text: str | Path | None = None,
    source_kind: str = "auto",
) -> dict[str, Any]:
    profile = profile or deepseek_v3_mla_profile()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(vocab_size=profile.vocab_size, seed=preset.seed)
    if source_text is None:
        segments = generate_dialogue_segments(segment_count=96, seed=preset.seed)
        source = {"kind": "synthetic", "path": None, "segments": len(segments)}
    else:
        source_path = Path(source_text)
        raw_text = source_path.read_text(encoding="utf-8")
        segments = segments_from_source_text(
            raw_text,
            source_name=source_path.name,
            source_kind=source_kind,
        )
        source = {
            "kind": source_kind,
            "path": str(source_path),
            "segments": len(segments),
        }
    tokens, token_index = _build_tokens_and_index(segments, tokenizer, preset.seq_len)
    trace = generate_access_trace(
        seq_len=preset.seq_len,
        topk=preset.topk,
        decode_steps=preset.decode_steps,
        seed=preset.seed,
    )

    text_path = output / "text.jsonl"
    tokens_path = output / "tokens.npy"
    token_index_path = output / "token_index.npy"
    kv_path = output / "kv_cache.dat"
    requests_path = output / "requests.npz"
    manifest_path = output / "manifest.json"

    _write_text_jsonl(text_path, segments)
    np.save(tokens_path, tokens)
    np.save(token_index_path, token_index, allow_pickle=False)
    create_kv_memmap(kv_path, tokens=tokens, profile=profile, seed=preset.seed)
    np.savez_compressed(
        requests_path,
        positions=trace.positions,
        weights=trace.weights,
        query_positions=trace.query_positions,
    )

    manifest = {
        "preset": preset.to_dict(),
        "model": profile.to_dict(),
        "files": {
            "manifest": "manifest.json",
            "text": "text.jsonl",
            "tokens": "tokens.npy",
            "token_index": "token_index.npy",
            "kv_cache": "kv_cache.dat",
            "requests": "requests.npz",
        },
        "source": source,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


class DatasetReader:
    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._closed = False
        self.requests: Any | None = None
        self.kv_cache: np.memmap | None = None
        self.corpus = ""
        self.segments: list[dict[str, Any]] = []
        if self.dataset_dir.is_symlink():
            raise ValueError("dataset root must not be a symlink")
        if _path_is_junction(self.dataset_dir):
            raise ValueError("dataset root must not be a junction")
        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(self.manifest, dict):
            raise ValueError("manifest must be an object")
        raw_schema_version = self.manifest.get("schema_version", 1)
        if isinstance(raw_schema_version, bool):
            raise ValueError("dataset schema version must be an integer")
        self.schema_version = int(raw_schema_version)
        if self.schema_version not in {1, 2}:
            raise ValueError(f"unsupported dataset schema version: {self.schema_version}")
        if self.schema_version == 2:
            if type(raw_schema_version) is not int:
                raise ValueError("v2 schema_version must be an integer")
            files = self._initialize_v2_manifest()
        else:
            self.preset = _dataclass_from_dict(
                DatasetPreset,
                self.manifest["preset"],
            )
            model_data = dict(self.manifest["model"])
            model_data.pop("kv_width", None)
            self.model_profile = _dataclass_from_dict(ModelProfile, model_data)
            self.logical_dtype = self.model_profile.dtype
            files = self._validate_v1_paths()
        try:
            self.tokens = np.load(
                self.dataset_dir / files["tokens"],
                allow_pickle=False,
            )
            self.token_index = np.load(self.dataset_dir / files["token_index"], allow_pickle=False)
            self.requests = np.load(
                self.dataset_dir / files["requests"],
                allow_pickle=False,
            )
            if self.schema_version == 2:
                self.corpus = (self.dataset_dir / files["corpus"]).read_text(
                    encoding="utf-8"
                )
                self.segments = self._read_v2_segments(
                    self.dataset_dir / files["text"]
                )
            self._validate_loaded_files()
            if self.schema_version == 2:
                self._validate_v2_content_identity()
            self.kv_cache = open_kv_memmap(
                self.dataset_dir / files["kv_cache"],
                seq_len=self.preset.seq_len,
                kv_width=self.model_profile.kv_width,
                logical_dtype=self.logical_dtype,
            )
            if self.schema_version == 2:
                self._validate_v2_kv_finiteness()
        except Exception:
            self.close()
            raise

    def _validate_loaded_files(self) -> None:
        expected_tokens_shape = (self.preset.seq_len,)
        if self.tokens.shape != expected_tokens_shape:
            raise ValueError(
                f"tokens shape {self.tokens.shape} does not match {expected_tokens_shape}"
            )
        if self.tokens.dtype != np.uint32:
            raise ValueError(f"tokens dtype {self.tokens.dtype} does not match uint32")

        if self.token_index.shape != expected_tokens_shape:
            raise ValueError(
                f"token_index shape {self.token_index.shape} does not match {expected_tokens_shape}"
            )
        expected_token_index_dtype = (
            V2_TOKEN_INDEX_DTYPE if self.schema_version == 2 else TOKEN_INDEX_DTYPE
        )
        if self.token_index.dtype != expected_token_index_dtype:
            raise ValueError(
                f"token_index dtype {self.token_index.dtype} "
                f"does not match {expected_token_index_dtype}"
            )

        if self.schema_version == 2:
            self._validate_v2_token_index()
            self._validate_v2_requests()
            return
        self._validate_v1_requests()

    @staticmethod
    def _require_mapping(value: Any, label: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"{label} must be an object")
        return value

    @staticmethod
    def _require_exact_int(value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must be an integer")
        return value

    @staticmethod
    def _require_nonempty_string(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} must be a non-empty string")
        return value

    @staticmethod
    def _require_sha256(value: Any, label: str) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{label} must be a lowercase SHA256 hex digest")
        return value

    @staticmethod
    def _safe_relative_path(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value or "\\" in value:
            raise ValueError(f"{label} must be a safe canonical relative path")
        path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if (
            path.is_absolute()
            or windows_path.is_absolute()
            or bool(windows_path.drive)
            or any(part in {"", ".", ".."} for part in path.parts)
            or path.as_posix() != value
        ):
            raise ValueError(f"{label} must be a safe canonical relative path")
        return value

    def _scan_v2_persistent_files(self) -> set[str]:
        if self.dataset_dir.is_symlink():
            raise ValueError("v2 dataset root must not be a symlink")
        if _path_is_junction(self.dataset_dir):
            raise ValueError("v2 dataset root must not be a junction")
        regular_files: set[str] = set()
        pending = [self.dataset_dir]
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    relative = path.relative_to(self.dataset_dir).as_posix()
                    if entry.is_symlink():
                        raise ValueError(
                            f"v2 persistent tree must not contain symlink: {relative}"
                        )
                    if _entry_is_junction(entry):
                        raise ValueError(
                            f"v2 persistent tree must not contain junction: {relative}"
                        )
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        regular_files.add(relative)
                    else:
                        raise ValueError(
                            f"v2 persistent tree has unsupported entry: {relative}"
                        )
        regular_files.discard("manifest.json")
        return regular_files

    def _validate_v1_paths(self) -> dict[str, str]:
        raw_files = self._require_mapping(self.manifest.get("files"), "files")
        files = {
            role: self._safe_relative_path(path, f"files.{role}")
            for role, path in raw_files.items()
        }
        required_roles = {
            "manifest",
            "text",
            "tokens",
            "token_index",
            "kv_cache",
            "requests",
        }
        missing_roles = sorted(required_roles - set(files))
        if missing_roles:
            raise ValueError(
                "v1 files missing roles: " + ", ".join(missing_roles)
            )

        root = self.dataset_dir.resolve(strict=True)
        for role, relative_path in files.items():
            candidate = self.dataset_dir
            for component in PurePosixPath(relative_path).parts:
                candidate /= component
                if candidate.is_symlink():
                    raise ValueError(
                        f"v1 files.{role} must not traverse symlink: "
                        f"{relative_path}"
                    )
                if _path_is_junction(candidate):
                    raise ValueError(
                        f"v1 files.{role} must not traverse junction: "
                        f"{relative_path}"
                    )
            try:
                candidate.resolve(strict=False).relative_to(root)
            except ValueError as exc:
                raise ValueError(
                    f"v1 files.{role} escapes dataset root: {relative_path}"
                ) from exc
        return files

    def _initialize_v2_manifest(self) -> dict[str, str]:
        required_top_level = {
            "schema_version",
            "dataset_id",
            "preset",
            "model",
            "tokenizer",
            "sources",
            "tokenization",
            "generation",
            "content_digests",
            "kv",
            "trace",
            "files",
            "file_hashes",
            "overlap_summary",
        }
        missing_top_level = sorted(required_top_level - set(self.manifest))
        if missing_top_level:
            raise ValueError(
                "v2 manifest missing keys: " + ", ".join(missing_top_level)
            )

        preset_data = self._require_mapping(self.manifest["preset"], "preset")
        required_preset_fields = {field.name for field in fields(DatasetPreset)}
        missing_preset = sorted(required_preset_fields - set(preset_data))
        if missing_preset:
            raise ValueError(
                "v2 preset missing keys: " + ", ".join(missing_preset)
            )
        self._require_nonempty_string(preset_data["name"], "preset.name")
        for name in (
            "seq_len",
            "topk",
            "decode_steps",
            "buffer_size",
            "seed",
            "history_steps",
            "first_query_position",
        ):
            self._require_exact_int(preset_data[name], f"preset.{name}")
        self.preset = _dataclass_from_dict(DatasetPreset, preset_data)
        validate_glm52_preset(self.preset)

        model_data = self._require_mapping(self.manifest["model"], "model")
        required_model_fields = {
            *(field.name for field in fields(ModelProfile)),
            "kv_width",
        }
        missing_model = sorted(required_model_fields - set(model_data))
        if missing_model:
            raise ValueError(
                "v2 model missing keys: " + ", ".join(missing_model)
            )
        model_constructor_data = dict(model_data)
        declared_kv_width = model_constructor_data.pop("kv_width")
        self.model_profile = _dataclass_from_dict(
            ModelProfile,
            model_constructor_data,
        )
        validate_canonical_glm52_profile(self.model_profile)
        if (
            self._require_exact_int(declared_kv_width, "model.kv_width")
            != self.model_profile.kv_width
        ):
            raise ValueError("model.kv_width must equal canonical GLM-5.2 width")

        tokenizer = self._require_mapping(
            self.manifest["tokenizer"],
            "tokenizer",
        )
        for name in ("model_id", "revision", "snapshot"):
            self._require_nonempty_string(tokenizer.get(name), f"tokenizer.{name}")
        validate_canonical_tokenizer_identity(
            tokenizer["model_id"],
            tokenizer["revision"],
            self.model_profile.vocab_size,
        )
        tokenization = self._require_mapping(
            self.manifest["tokenization"],
            "tokenization",
        )
        expected_tokenization = {
            "add_special_tokens": False,
            "offset_mapping": "corpus-global-half-open",
            "truncation": "token-boundary",
            "repeat_segments": False,
        }
        if any(
            tokenization.get(name) != expected
            or type(tokenization.get(name)) is not type(expected)
            for name, expected in expected_tokenization.items()
        ):
            raise ValueError(
                "tokenization policy does not match schema v2"
            )

        sources = self.manifest["sources"]
        validate_canonical_source_records(sources)
        self._v2_manifest_sources = sources
        self._v2_manifest_source_ids = {
            source["source_id"] for source in sources
        }

        self._validate_v2_manifest_values()
        files = self._validate_v2_paths_and_hashes()

        dataset_id = self._require_sha256(
            self.manifest["dataset_id"],
            "dataset_id",
        )
        self._v2_dataset_id = dataset_id
        self._validate_v2_content_digest_manifest()
        self._validate_v2_manifest_dataset_id()

        report_path = self.dataset_dir / files["overlap_report"]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report = self._require_mapping(report, "overlap report")
        if report.get("ok") is not True:
            raise ValueError("overlap report ok must be true")
        assert_valid_overlap_report(report)
        if report.get("schema_version") != 2:
            raise ValueError("overlap report schema_version must be 2")
        if report.get("dataset_id") != dataset_id:
            raise ValueError("overlap report dataset_id does not match manifest")
        if report.get("kv_finite") != self.manifest["kv"]["finite_check"]:
            raise ValueError(
                "overlap report kv_finite does not match manifest"
            )
        if report.get("generation") != self.manifest["generation"]:
            raise ValueError(
                "overlap report generation does not match manifest"
            )
        if report.get("content_digests") != self.manifest["content_digests"]:
            raise ValueError(
                "overlap report content_digests does not match manifest"
            )
        if report.get("rows") != self.preset.decode_steps:
            raise ValueError("overlap report rows do not match preset")
        if report.get("topk") != self.preset.topk:
            raise ValueError("overlap report topk does not match preset")
        targets = OverlapTargets.from_ratios(
            self.preset.topk,
            DEFAULT_OVERLAP_RATIOS,
        )
        windows = report.get("windows")
        if (
            not isinstance(windows, list)
            or len(windows) != self.preset.history_steps
            or any(
                not isinstance(item, dict)
                or item.get("k") != window
                or item.get("target_count")
                != targets.cumulative_counts[window - 1]
                for window, item in enumerate(windows, start=1)
            )
        ):
            raise ValueError(
                "overlap report trace targets do not match manifest"
            )
        age_quotas = report.get("age_quotas")
        expected_age_quotas = [
            (
                age if age <= self.preset.history_steps else 0,
                target,
            )
            for age, target in enumerate(targets.age_counts, start=1)
        ]
        if (
            not isinstance(age_quotas, list)
            or len(age_quotas) != len(expected_age_quotas)
            or any(
                not isinstance(item, dict)
                or item.get("age") != expected_age
                or item.get("target_count") != expected_count
                for item, (expected_age, expected_count) in zip(
                    age_quotas,
                    expected_age_quotas,
                    strict=True,
                )
            )
        ):
            raise ValueError(
                "overlap report trace targets do not match manifest"
            )
        baseline = self._require_mapping(
            report.get("baseline_lru"),
            "overlap report baseline_lru",
        )
        integer_baseline_fields = (
            "total_requests",
            "hits",
            "misses",
            "ddr_loads",
            "evictions",
            "unique_positions_requested",
            "estimated_ddr_bytes",
        )
        float_baseline_fields = (
            "hit_rate",
            "mean_misses_per_step",
            "misses_per_step_p50",
            "misses_per_step_p95",
            "misses_per_step_p99",
            "latency_proxy",
        )
        for field_name in integer_baseline_fields:
            value = baseline.get(field_name)
            if type(value) is not int:
                raise ValueError(
                    f"overlap report baseline_lru {field_name} must be an integer"
                )
            if value < 0:
                raise ValueError(
                    f"overlap report baseline_lru {field_name} must be non-negative"
                )
        for field_name in float_baseline_fields:
            value = baseline.get(field_name)
            if type(value) is not float or not math.isfinite(value):
                raise ValueError(
                    f"overlap report baseline_lru {field_name} "
                    "must be a finite float"
                )
        expected_requests = report["rows"] * report["topk"]
        if baseline["total_requests"] != expected_requests:
            raise ValueError(
                "overlap report baseline_lru total_requests does not match preset"
            )
        if baseline["hits"] + baseline["misses"] != baseline["total_requests"]:
            raise ValueError(
                "overlap report baseline_lru hits + misses "
                "must equal total_requests"
            )
        if baseline["ddr_loads"] != baseline["misses"]:
            raise ValueError(
                "overlap report baseline_lru ddr_loads must equal misses"
            )
        expected_hit_rate = baseline["hits"] / baseline["total_requests"]
        if not math.isclose(
            baseline["hit_rate"],
            expected_hit_rate,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "overlap report baseline_lru hit_rate does not match hits"
            )
        expected_ddr_bytes = baseline["misses"] * self.model_profile.kv_width * 2
        if baseline["estimated_ddr_bytes"] != expected_ddr_bytes:
            raise ValueError(
                "overlap report baseline_lru estimated_ddr_bytes "
                "does not match misses"
            )
        if baseline["unique_positions_requested"] > baseline["total_requests"]:
            raise ValueError(
                "overlap report baseline_lru unique_positions_requested "
                "must not exceed total_requests"
            )
        expected_mean_misses = baseline["misses"] / report["rows"]
        if not math.isclose(
            baseline["mean_misses_per_step"],
            expected_mean_misses,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "overlap report baseline_lru mean_misses_per_step "
                "does not match misses"
            )
        if self.manifest["overlap_summary"] != report:
            raise ValueError("overlap_summary does not match overlap report")

        self._v2_overlap_report = report
        self.logical_dtype = "bfloat16"
        return files

    def _validate_v2_manifest_dataset_id(self) -> None:
        tokenizer = self.manifest["tokenizer"]
        expected_dataset_id = canonical_dataset_id(
            preset=self.manifest["preset"],
            profile=self.manifest["model"],
            sources=self.manifest["sources"],
            tokenizer={
                "model_id": tokenizer["model_id"],
                "revision": tokenizer["revision"],
                "vocab_size": self.model_profile.vocab_size,
            },
            generation=self.manifest["generation"],
            content_digests=self.manifest["content_digests"],
        )
        if self._v2_dataset_id != expected_dataset_id:
            raise ValueError(
                f"dataset_id mismatch: {self._v2_dataset_id} "
                f"!= {expected_dataset_id}"
            )

    def _validate_v2_manifest_values(self) -> None:
        kv = self._require_mapping(self.manifest["kv"], "kv")
        expected_file_bytes = self.preset.seq_len * 1152
        expected_kv = {
            "logical_dtype": "bfloat16",
            "storage_dtype": "uint16",
            "shape": [self.preset.seq_len, 576],
            "row_bytes": 1152,
            "file_bytes": expected_file_bytes,
        }
        for name, expected in expected_kv.items():
            if kv.get(name) != expected or type(kv.get(name)) is not type(expected):
                raise ValueError(
                    f"v2 KV {name} must be {expected!r}"
                )
        expected_finite = {
            "total_values": self.preset.seq_len * 576,
            "finite_values": self.preset.seq_len * 576,
            "non_finite_values": 0,
            "all_finite": True,
        }
        finite_check = self._require_mapping(
            kv.get("finite_check"),
            "kv.finite_check",
        )
        if finite_check != expected_finite:
            raise ValueError(
                "v2 KV finite_check must declare every BF16 value finite"
            )
        for name, expected in {
            "chunk_size": 1024,
            "distribution": "clipped_normal_std_0.25",
            "seed": self.preset.seed,
        }.items():
            if kv.get(name) != expected or type(kv.get(name)) is not type(expected):
                raise ValueError(f"v2 KV {name} must be {expected!r}")
        numpy_version = self._require_nonempty_string(
            kv.get("numpy_version"),
            "kv.numpy_version",
        )
        expected_generation = canonical_generation_parameters(
            self.preset,
            self.model_profile,
            numpy_version=numpy_version,
        )
        if self.manifest["generation"] != expected_generation:
            raise ValueError(
                "generation parameters do not match canonical algorithms"
            )

        trace = self._require_mapping(self.manifest["trace"], "trace")
        targets = OverlapTargets.from_ratios(
            self.preset.topk,
            DEFAULT_OVERLAP_RATIOS,
        )
        expected_trace = {
            "target_ratios": list(DEFAULT_OVERLAP_RATIOS),
            "target_counts": list(targets.cumulative_counts),
            "age_counts": list(targets.age_counts),
        }
        if any(trace.get(name) != value for name, value in expected_trace.items()):
            raise ValueError("trace targets do not match canonical overlap targets")

    def _validate_v2_paths_and_hashes(self) -> dict[str, str]:
        files_value = self._require_mapping(self.manifest["files"], "files")
        required_roles = {
            "manifest",
            "corpus",
            "text",
            "tokens",
            "token_index",
            "tokenizer",
            "kv_cache",
            "requests",
            "overlap_report",
        }
        missing_roles = sorted(required_roles - set(files_value))
        if missing_roles:
            raise ValueError(
                "v2 files missing roles: " + ", ".join(missing_roles)
            )
        files = {
            role: self._safe_relative_path(path, f"files.{role}")
            for role, path in files_value.items()
        }
        if len(set(files.values())) != len(files):
            raise ValueError("files role paths must be unique")
        if files["manifest"] != "manifest.json":
            raise ValueError("files.manifest must be manifest.json")

        tokenizer = self.manifest["tokenizer"]
        snapshot = self._safe_relative_path(
            tokenizer["snapshot"],
            "tokenizer.snapshot",
        )
        if snapshot != files["tokenizer"]:
            raise ValueError("tokenizer snapshot must match files.tokenizer")
        snapshot_path = self.dataset_dir / snapshot
        if snapshot_path.is_symlink():
            raise ValueError("tokenizer snapshot must not be a symlink")
        if _path_is_junction(snapshot_path):
            raise ValueError("tokenizer snapshot must not be a junction")
        if not snapshot_path.is_dir():
            raise ValueError("tokenizer snapshot must be a real directory")

        hashes_value = self._require_mapping(
            self.manifest["file_hashes"],
            "file_hashes",
        )
        file_hashes: dict[str, str] = {}
        for raw_path, raw_digest in hashes_value.items():
            path = self._safe_relative_path(raw_path, "file_hashes path")
            if path == "manifest.json":
                raise ValueError("root manifest.json must not be self-hashed")
            file_hashes[path] = self._require_sha256(
                raw_digest,
                f"file_hashes[{path}]",
            )

        actual_files = self._scan_v2_persistent_files()
        if set(file_hashes) != actual_files:
            missing = sorted(actual_files - set(file_hashes))
            extra = sorted(set(file_hashes) - actual_files)
            raise ValueError(
                "file_hashes must exactly match persistent regular files; "
                f"missing={missing}, extra={extra}"
            )

        for role, path in files.items():
            if role in {"manifest", "tokenizer"}:
                continue
            if path not in file_hashes:
                raise ValueError(
                    f"files role path must be hashed: {role}={path}"
                )
        snapshot_prefix = snapshot + "/"
        if not any(path.startswith(snapshot_prefix) for path in file_hashes):
            raise ValueError("tokenizer snapshot must contain hashed files")

        for relative_path in sorted(file_hashes):
            persistent_path = self.dataset_dir / relative_path
            if persistent_path.is_symlink():
                raise ValueError(
                    f"v2 persistent tree must not contain symlink: {relative_path}"
                )
            if _path_is_junction(persistent_path):
                raise ValueError(
                    f"v2 persistent tree must not contain junction: {relative_path}"
                )
            actual_hash = sha256_file(persistent_path)
            expected_hash = file_hashes[relative_path]
            if actual_hash != expected_hash:
                raise ValueError(
                    f"file hash mismatch for {relative_path}: "
                    f"{actual_hash} != {expected_hash}"
                )
        return files

    def _validate_v2_content_digest_manifest(self) -> None:
        content = self._require_mapping(
            self.manifest["content_digests"],
            "content_digests",
        )
        expected_keys = {
            "corpus_utf8",
            "segments_json",
            "tokens",
            "token_index",
            "trace",
        }
        if set(content) != expected_keys:
            raise ValueError("content_digests keys do not match schema v2")
        for name in expected_keys - {"trace"}:
            self._require_sha256(content[name], f"content_digests.{name}")
        trace = self._require_mapping(
            content["trace"],
            "content_digests.trace",
        )
        if set(trace) != set(TRACE_ARRAY_NAMES):
            raise ValueError(
                "content_digests.trace must cover all six trace arrays"
            )
        for name in TRACE_ARRAY_NAMES:
            self._require_sha256(
                trace[name],
                f"content_digests.trace.{name}",
            )

    def _validate_v1_requests(self) -> None:
        expected_keys = {"positions", "weights", "query_positions"}
        request_keys = set(self.requests.files)
        missing_keys = sorted(expected_keys - request_keys)
        if missing_keys:
            raise ValueError(f"requests.npz missing keys: {', '.join(missing_keys)}")

        expected_matrix_shape = (self.preset.decode_steps, self.preset.topk)
        if self.requests["positions"].shape != expected_matrix_shape:
            raise ValueError(
                f"positions shape {self.requests['positions'].shape} "
                f"does not match {expected_matrix_shape}"
            )
        if self.requests["positions"].dtype != np.int32:
            raise ValueError(
                f"positions dtype {self.requests['positions'].dtype} does not match int32"
            )
        if np.any(
            (self.requests["positions"] < 0)
            | (self.requests["positions"] >= self.preset.seq_len)
        ):
            raise ValueError(
                f"request positions range must be within [0, {self.preset.seq_len})"
            )
        if self.requests["weights"].shape != expected_matrix_shape:
            raise ValueError(
                f"weights shape {self.requests['weights'].shape} "
                f"does not match {expected_matrix_shape}"
            )
        if self.requests["weights"].dtype != np.float32:
            raise ValueError(
                f"weights dtype {self.requests['weights'].dtype} does not match float32"
            )

        expected_query_shape = (self.preset.decode_steps,)
        if self.requests["query_positions"].shape != expected_query_shape:
            raise ValueError(
                f"query_positions shape {self.requests['query_positions'].shape} "
                f"does not match {expected_query_shape}"
            )
        if self.requests["query_positions"].dtype != np.int32:
            raise ValueError(
                f"query_positions dtype {self.requests['query_positions'].dtype} "
                "does not match int32"
            )
        if np.any(
            (self.requests["query_positions"] < 0)
            | (self.requests["query_positions"] >= self.preset.seq_len)
        ):
            raise ValueError(
                f"query positions range must be within [0, {self.preset.seq_len})"
            )

    @staticmethod
    def _read_v2_segments(path: Path) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ValueError(f"text.jsonl line {line_number} is empty")
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(
                        f"text.jsonl line {line_number} must contain an object"
                    )
                segments.append(record)
        return segments

    def _validate_v2_token_index(self) -> None:
        if not self.segments:
            raise ValueError("text.jsonl must contain at least one segment")
        required_segment_keys = {
            "segment_id",
            "source_id",
            "source_title",
            "ebook_id",
            "author",
            "url",
            "license",
            "conversation_id",
            "turn_id",
            "speaker",
            "corpus_char_start",
            "corpus_char_end",
            "text",
        }
        integer_fields = {
            "segment_id",
            "ebook_id",
            "conversation_id",
            "turn_id",
            "corpus_char_start",
            "corpus_char_end",
        }
        string_fields = {
            "source_id",
            "source_title",
            "author",
            "url",
            "license",
            "speaker",
            "text",
        }
        expected_start = 0
        for expected_id, segment in enumerate(self.segments):
            missing = sorted(required_segment_keys - set(segment))
            if missing:
                raise ValueError(
                    f"text.jsonl segment {expected_id} missing keys: {', '.join(missing)}"
                )
            for field_name in integer_fields:
                if (
                    isinstance(segment[field_name], bool)
                    or not isinstance(segment[field_name], int)
                ):
                    raise ValueError(
                        f"text.jsonl segment {expected_id} {field_name} "
                        "must be an integer"
                    )
            for field_name in string_fields:
                if not isinstance(segment[field_name], str):
                    raise ValueError(
                        f"text.jsonl segment {expected_id} {field_name} "
                        "must be a string"
                    )
            if segment["segment_id"] != expected_id:
                raise ValueError("text.jsonl segment_id must match line order")
            start = segment["corpus_char_start"]
            end = segment["corpus_char_end"]
            if start != expected_start:
                raise ValueError(
                    "text.jsonl segment ranges must form a contiguous partition"
                )
            if not 0 <= start < end <= len(self.corpus):
                raise ValueError("text.jsonl has invalid global character offsets")
            if self.corpus[start:end] != segment["text"]:
                raise ValueError("text.jsonl text does not match corpus.txt")
            expected_start = end
        if expected_start != len(self.corpus):
            raise ValueError("text.jsonl segment ranges must cover corpus.txt")

        positions = self.token_index["position"]
        expected_positions = np.arange(self.preset.seq_len, dtype=np.int32)
        if not np.array_equal(positions, expected_positions):
            raise ValueError("token_index position values must be contiguous")
        if not np.array_equal(self.token_index["token_id"], self.tokens):
            raise ValueError("token_index token_id values must match tokens.npy")
        if np.any(self.tokens >= self.model_profile.vocab_size):
            raise ValueError("token IDs must be within the canonical vocab")

        segment_ids = self.token_index["segment_id"]
        if np.any((segment_ids < 0) | (segment_ids >= len(self.segments))):
            raise ValueError("token_index segment_id is out of range")
        starts = self.token_index["char_start"]
        ends = self.token_index["char_end"]
        if np.any((starts < 0) | (ends <= starts) | (ends > len(self.corpus))):
            raise ValueError("token_index has invalid global character offsets")
        if starts.size > 1 and np.any(starts[1:] < ends[:-1]):
            raise ValueError("token_index global character offsets overlap")

        segment_starts = np.asarray(
            [segment["corpus_char_start"] for segment in self.segments],
            dtype=np.int64,
        )
        segment_ends = np.asarray(
            [segment["corpus_char_end"] for segment in self.segments],
            dtype=np.int64,
        )
        if np.any(starts < segment_starts[segment_ids]) or np.any(
            ends > segment_ends[segment_ids]
        ):
            raise ValueError("token_index offsets do not belong to segment_id")
        if not np.array_equal(
            np.unique(segment_ids),
            np.arange(len(self.segments), dtype=np.int32),
        ):
            raise ValueError("every text.jsonl segment must be referenced by tokens")

        validate_canonical_segment_provenance(
            self.segments,
            self._v2_manifest_sources,
        )

        if self._v2_manifest_source_ids:
            actual_source_ids = {
                self.segments[int(segment_id)]["source_id"]
                for segment_id in np.unique(segment_ids)
            }
            missing = sorted(self._v2_manifest_source_ids - actual_source_ids)
            extra = sorted(actual_source_ids - self._v2_manifest_source_ids)
            if missing or extra:
                raise ValueError(
                    "token provenance does not close over manifest sources: "
                    f"missing={missing}, extra={extra}"
                )

    def _validate_v2_requests(self) -> None:
        expected_keys = {
            "positions",
            "scores",
            "reuse_age",
            "query_positions",
            "history_positions",
            "history_query_positions",
        }
        request_keys = set(self.requests.files)
        if request_keys != expected_keys:
            missing = sorted(expected_keys - request_keys)
            extra = sorted(request_keys - expected_keys)
            raise ValueError(
                f"requests.npz keys must be exactly the six v2 keys; "
                f"missing={missing}, extra={extra}"
            )

        matrix_shape = (self.preset.decode_steps, self.preset.topk)
        history_shape = (self.preset.history_steps, self.preset.topk)
        specs = (
            ("positions", matrix_shape, np.dtype(np.int32)),
            ("scores", matrix_shape, np.dtype(np.float32)),
            ("reuse_age", matrix_shape, np.dtype(np.int8)),
            ("query_positions", (self.preset.decode_steps,), np.dtype(np.int32)),
            ("history_positions", history_shape, np.dtype(np.int32)),
            (
                "history_query_positions",
                (self.preset.history_steps,),
                np.dtype(np.int32),
            ),
        )
        for name, shape, dtype in specs:
            value = self.requests[name]
            if value.shape != shape:
                raise ValueError(f"{name} shape {value.shape} does not match {shape}")
            if value.dtype != dtype:
                raise ValueError(f"{name} dtype {value.dtype} does not match {dtype}")

        positions = self.requests["positions"]
        history_positions = self.requests["history_positions"]
        query_positions = self.requests["query_positions"]
        history_queries = self.requests["history_query_positions"]
        if np.any((positions < 0) | (positions >= self.preset.seq_len)):
            raise ValueError("request positions range is invalid")
        if np.any(
            (history_positions < 0) | (history_positions >= self.preset.seq_len)
        ):
            raise ValueError("history request positions range is invalid")
        if np.any(
            (query_positions < 0) | (query_positions >= self.preset.seq_len)
        ):
            raise ValueError("query positions range is invalid")
        if np.any(
            (history_queries < 0) | (history_queries >= self.preset.seq_len)
        ):
            raise ValueError("history query positions range is invalid")
        if query_positions.size > 1 and np.any(np.diff(query_positions) != 1):
            raise ValueError("query_positions must be contiguous")
        if history_queries.size > 1 and np.any(np.diff(history_queries) != 1):
            raise ValueError("history_query_positions must be contiguous")
        if (
            query_positions.size
            and history_queries.size
            and history_queries[-1] + 1 != query_positions[0]
        ):
            raise ValueError("history and formal query ranges must be bridged")
        expected_queries = np.arange(
            self.preset.first_query_position,
            self.preset.first_query_position + self.preset.decode_steps,
            dtype=np.int32,
        )
        expected_history_queries = np.arange(
            self.preset.first_query_position - self.preset.history_steps,
            self.preset.first_query_position,
            dtype=np.int32,
        )
        if not np.array_equal(query_positions, expected_queries):
            raise ValueError("query_positions do not match the preset query range")
        if not np.array_equal(history_queries, expected_history_queries):
            raise ValueError(
                "history_query_positions do not match the preset query range"
            )
        if np.any(positions >= query_positions[:, None]):
            raise ValueError("request positions violate causal ordering")
        if np.any(history_positions >= history_queries[:, None]):
            raise ValueError("history request positions violate causal ordering")
        scores = self.requests["scores"]
        if not np.isfinite(scores).all():
            raise ValueError("scores must be finite")
        if np.any(scores[:, :-1] < scores[:, 1:]):
            raise ValueError("scores must be ordered descending")
        reuse_age = self.requests["reuse_age"]
        if np.any((reuse_age < 0) | (reuse_age > self.preset.history_steps)):
            raise ValueError("reuse_age values are out of range")
        self._validate_v2_trace_and_baseline(
            OverlapTrace(
                positions=positions,
                scores=scores,
                reuse_age=reuse_age,
                query_positions=query_positions,
                history_positions=history_positions,
                history_query_positions=history_queries,
            )
        )

    @staticmethod
    def _reports_equal(actual: Any, expected: Any) -> bool:
        if isinstance(actual, float) or isinstance(expected, float):
            return (
                isinstance(actual, (int, float))
                and isinstance(expected, (int, float))
                and math.isclose(
                    float(actual),
                    float(expected),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            )
        if isinstance(actual, dict) and isinstance(expected, dict):
            return actual.keys() == expected.keys() and all(
                DatasetReader._reports_equal(actual[key], expected[key])
                for key in actual
            )
        if isinstance(actual, list) and isinstance(expected, list):
            return len(actual) == len(expected) and all(
                DatasetReader._reports_equal(left, right)
                for left, right in zip(actual, expected, strict=True)
            )
        return actual == expected

    def _validate_v2_trace_and_baseline(self, trace: OverlapTrace) -> None:
        targets = OverlapTargets.from_ratios(
            self.preset.topk,
            DEFAULT_OVERLAP_RATIOS,
        )
        recomputed_report = analyze_overlap_trace(
            trace,
            targets,
            seq_len=self.preset.seq_len,
        )
        assert_valid_overlap_report(recomputed_report)
        persisted_report = self._v2_overlap_report
        for key, expected_value in recomputed_report.items():
            actual_value = persisted_report.get(key)
            if not self._reports_equal(actual_value, expected_value):
                raise ValueError(
                    f"overlap report {key} does not match loaded requests"
                )

        expected_baseline = simulate_trace(
            positions=trace.positions,
            buffer_size=self.preset.buffer_size,
            policy_name="lru",
            kv_bytes_per_token=1152,
            seed=self.preset.seed,
        )
        baseline = self._require_mapping(
            persisted_report.get("baseline_lru"),
            "overlap report baseline_lru",
        )
        if baseline.keys() != expected_baseline.keys():
            raise ValueError(
                "overlap report baseline_lru keys do not match loaded requests"
            )
        for key, expected_value in expected_baseline.items():
            actual_value = baseline[key]
            if not self._reports_equal(actual_value, expected_value):
                raise ValueError(
                    f"overlap report baseline_lru {key} "
                    "does not match loaded requests"
                )

    def _validate_v2_content_identity(self) -> None:
        trace_arrays = {
            name: np.asarray(self.requests[name])
            for name in TRACE_ARRAY_NAMES
        }
        actual_digests = canonical_content_digests(
            corpus=self.corpus,
            segments=self.segments,
            tokens=self.tokens,
            token_index=self.token_index,
            trace_arrays=trace_arrays,
        )
        if actual_digests != self.manifest["content_digests"]:
            raise ValueError(
                "content digests do not match loaded persistent arrays"
            )
        tokenizer = self.manifest["tokenizer"]
        expected_dataset_id = canonical_dataset_id(
            preset=self.manifest["preset"],
            profile=self.manifest["model"],
            sources=self.manifest["sources"],
            tokenizer={
                "model_id": tokenizer["model_id"],
                "revision": tokenizer["revision"],
                "vocab_size": self.model_profile.vocab_size,
            },
            generation=self.manifest["generation"],
            content_digests=actual_digests,
        )
        if self._v2_dataset_id != expected_dataset_id:
            raise ValueError(
                f"dataset_id mismatch: {self._v2_dataset_id} "
                f"!= {expected_dataset_id}"
            )

    def _validate_v2_kv_finiteness(self) -> None:
        if self.kv_cache is None:
            raise RuntimeError("KV cache is not open")
        actual = analyze_bf16_finiteness(
            self.kv_cache,
            chunk_rows=int(self.manifest["kv"]["chunk_size"]),
        )
        assert_finite_bf16(actual)
        if actual != self.manifest["kv"]["finite_check"]:
            raise ValueError(
                "v2 KV finite_check does not match persisted BF16 values"
            )
        if actual != self._v2_overlap_report["kv_finite"]:
            raise ValueError(
                "overlap report kv_finite does not match persisted BF16 values"
            )

    def close(self) -> None:
        if self.requests is not None and hasattr(self.requests, "close"):
            self.requests.close()
        self.requests = None
        if self.kv_cache is not None:
            mmap = getattr(self.kv_cache, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self.kv_cache = None
        self._closed = True

    def __enter__(self) -> DatasetReader:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("DatasetReader is closed")

    def _check_position(self, position: int) -> None:
        self._ensure_open()
        if position < 0 or position >= self.preset.seq_len:
            raise IndexError(f"position out of range: {position}")

    def token_id(self, position: int) -> int:
        self._check_position(position)
        return int(self.tokens[position])

    def token_record(self, position: int) -> dict[str, Any]:
        self._check_position(position)
        row = self.token_index[position]
        if self.schema_version == 2:
            segment = self.segments[int(row["segment_id"])]
            char_start = int(row["char_start"])
            char_end = int(row["char_end"])
            return {
                "position": int(row["position"]),
                "token_id": int(row["token_id"]),
                "piece": self.corpus[char_start:char_end],
                "segment_id": int(row["segment_id"]),
                "conversation_id": int(segment["conversation_id"]),
                "turn_id": int(segment["turn_id"]),
                "speaker": str(segment["speaker"]),
                "source_id": str(segment["source_id"]),
                "source_title": str(segment["source_title"]),
                "ebook_id": int(segment["ebook_id"]),
                "author": str(segment["author"]),
                "url": str(segment["url"]),
                "license": str(segment["license"]),
                "char_start": char_start,
                "char_end": char_end,
            }
        return {
            "position": int(row["position"]),
            "token_id": int(row["token_id"]),
            "segment_id": int(row["segment_id"]),
            "conversation_id": int(row["conversation_id"]),
            "turn_id": int(row["turn_id"]),
            "role": str(row["role"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
        }

    def kv(self, position: int) -> np.ndarray:
        self._check_position(position)
        if self.kv_cache is None:
            raise RuntimeError("DatasetReader is closed")
        return np.asarray(self.kv_cache[position])

    def request_positions(self, step: int) -> np.ndarray:
        self._ensure_open()
        positions = self.requests["positions"]
        if step < 0 or step >= positions.shape[0]:
            raise IndexError(f"step out of range: {step}")
        return positions[step]
