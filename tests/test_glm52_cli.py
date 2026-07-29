from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from kvbuffer.config import DatasetPreset, glm52_dsa_profile
from kvbuffer.dataset import DatasetReader
from kvbuffer.glm52_dataset import build_glm52_dataset
from kvbuffer.glm52_text import GLM52_DIALOGUE_SOURCES, parse_play_source
from kvbuffer.hf_tokenizer import HfTokenizerAdapter


ROOT = Path(__file__).parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, body: bytes, final_url: str) -> None:
        self._body = body
        self._final_url = final_url

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._final_url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeFastTokenizer:
    is_fast = True
    vocab_size = 154_880

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return {"input_ids": [1], "offset_mapping": [(0, len(text))]}

    def save_pretrained(self, output):
        Path(output, "tokenizer.json").write_text("{}", encoding="utf-8")


def _gutenberg_text(label: str) -> str:
    return (
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
        f"SPEAKER. {label} dialogue\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
    )


def _source_record(source, body: bytes, *, final_url: str | None = None) -> dict:
    return {
        "source_id": source.source_id,
        "ebook_id": source.ebook_id,
        "title": source.title,
        "author": source.author,
        "url": source.url,
        "final_url": final_url or source.url,
        "file": f"{source.source_id}.txt",
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "license": source.license,
    }


def _write_source_suite(output: Path, label: str = "old") -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for source in GLM52_DIALOGUE_SOURCES:
        body = _gutenberg_text(f"{label}-{source.source_id}").encode("utf-8")
        (output / f"{source.source_id}.txt").write_bytes(body)
        records.append(_source_record(source, body, final_url=f"{source.url}?{label}=1"))
    (output / "sources.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return records


def _source_suite_bytes(output: Path) -> dict[str, bytes]:
    names = ["sources.json"] + [
        f"{source.source_id}.txt" for source in GLM52_DIALOGUE_SOURCES
    ]
    return {name: (output / name).read_bytes() for name in names}


def _build_v2_fixture(output: Path) -> Path:
    segments = []
    records = []
    for conversation_id, source in enumerate(GLM52_DIALOGUE_SOURCES):
        text = (
            "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
            + "\n\n".join(
                f"SPEAKER. {source.source_id} fixture line {index}"
                for index in range(600)
            )
            + "\n*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
        )
        body = text.encode("utf-8")
        segments.extend(parse_play_source(text, source, conversation_id))
        records.append(_source_record(source, body))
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
        seed=7,
    )
    build_glm52_dataset(
        output,
        segments=segments,
        tokenizer=tokenizer,
        preset=preset,
        profile=profile,
        source_records=records,
    )
    return output


def test_glm52_cli_help_is_available_without_network():
    for script in (
        "scripts/check_glm52_build_env.py",
        "scripts/download_glm52_sources.py",
        "scripts/generate_glm52_dataset.py",
        "scripts/validate_dataset.py",
    ):
        result = subprocess.run(
            [sys.executable, script, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "usage:" in result.stdout.lower()


def test_formal_build_constraints_and_environment_gate():
    constraints = (ROOT / "constraints" / "glm52-artifact.txt").read_text(
        encoding="utf-8"
    )
    assert constraints == "numpy==2.5.0\ntransformers==5.12.0\n"
    module = load_script("check_glm52_build_env.py")

    payload = module.validate_build_environment(
        python_version=(3, 12),
        installed_versions={
            "numpy": "2.5.0",
            "transformers": "5.12.0",
        },
    )

    assert payload["ok"] is True
    with pytest.raises(RuntimeError, match="numpy==2.5.0"):
        module.validate_build_environment(
            python_version=(3, 12),
            installed_versions={
                "numpy": "2.4.0",
                "transformers": "5.12.0",
            },
        )
    with pytest.raises(RuntimeError, match="transformers==5.12.0"):
        module.validate_build_environment(
            python_version=(3, 12),
            installed_versions={
                "numpy": "2.5.0",
                "transformers": "5.11.0",
            },
        )
    with pytest.raises(RuntimeError, match="Python 3.12"):
        module.validate_build_environment(
            python_version=(3, 13),
            installed_versions={
                "numpy": "2.5.0",
                "transformers": "5.12.0",
            },
        )


def test_download_sources_writes_verified_manifest_in_fixed_order(tmp_path):
    module = load_script("download_glm52_sources.py")
    calls = []

    def opener(url):
        calls.append(url)
        return FakeResponse(("\ufeff" + _gutenberg_text(url)).encode("utf-8"), url + "?final=1")

    records = module.download_sources(tmp_path, opener=opener)
    manifest = json.loads((tmp_path / "sources.json").read_text(encoding="utf-8"))

    assert calls == [source.url for source in GLM52_DIALOGUE_SOURCES]
    assert [record["source_id"] for record in records] == [
        source.source_id for source in GLM52_DIALOGUE_SOURCES
    ]
    assert manifest == records
    for source, record in zip(GLM52_DIALOGUE_SOURCES, records, strict=True):
        path = tmp_path / record["file"]
        assert record["ebook_id"] == source.ebook_id
        assert record["url"] == source.url
        assert record["title"] == source.title
        assert record["author"] == source.author
        assert record["license"] == source.license
        assert record["final_url"] == source.url + "?final=1"
        assert record["bytes"] == path.stat().st_size
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_download_force_only_replaces_existing_source_atomically(tmp_path):
    module = load_script("download_glm52_sources.py")
    first = GLM52_DIALOGUE_SOURCES[0]
    existing = tmp_path / f"{first.source_id}.txt"
    existing.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        module.download_sources(tmp_path, opener=lambda url: FakeResponse(b"new", url))
    assert existing.read_text(encoding="utf-8") == "existing"

    records = module.download_sources(
        tmp_path,
        force=True,
        opener=lambda url: FakeResponse(_gutenberg_text(url).encode(), url),
    )
    assert existing.read_bytes() == _gutenberg_text(first.url).encode()
    assert not list(tmp_path.glob(".*.tmp"))
    assert len(records) == 4


def test_download_failure_on_second_source_preserves_existing_suite(tmp_path):
    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"
    _write_source_suite(output)
    before = _source_suite_bytes(output)
    calls = []

    def opener(url):
        calls.append(url)
        if len(calls) == 2:
            raise OSError("injected source failure")
        return FakeResponse(_gutenberg_text(f"new-{url}").encode("utf-8"), url)

    with pytest.raises(OSError, match="injected source failure"):
        module.download_sources(output, force=True, opener=opener)

    assert calls == [source.url for source in GLM52_DIALOGUE_SOURCES[:2]]
    assert _source_suite_bytes(output) == before
    assert not list(tmp_path.glob(".sources.staging-*"))
    assert not list(tmp_path.glob(".sources.backup-*"))


def test_download_force_rejects_concurrent_target_replacement(tmp_path):
    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"
    _write_source_suite(output)
    calls = []

    def opener(url):
        calls.append(url)
        if len(calls) == 1:
            for child in output.iterdir():
                child.unlink()
            output.rmdir()
            output.mkdir()
            (output / "concurrent.txt").write_text("keep me", encoding="utf-8")
        return FakeResponse(_gutenberg_text(f"new-{url}").encode("utf-8"), url)

    with pytest.raises(FileExistsError, match="changed during build"):
        module.download_sources(output, force=True, opener=opener)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert not (output / "sources.json").exists()
    assert not list(tmp_path.glob(".sources.backup-*"))


def test_download_fresh_failure_leaves_no_partial_output(tmp_path):
    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"

    def opener(url):
        if url == GLM52_DIALOGUE_SOURCES[1].url:
            raise OSError("injected fresh failure")
        return FakeResponse(_gutenberg_text(url).encode("utf-8"), url)

    with pytest.raises(OSError, match="injected fresh failure"):
        module.download_sources(output, opener=opener)

    assert not output.exists()
    assert not list(tmp_path.glob(".sources.staging-*"))
    assert not list(tmp_path.glob(".sources.backup-*"))


def test_download_manifest_only_collision_rejects_before_opening(tmp_path):
    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"
    output.mkdir()
    (output / "sources.json").write_text("[]\n", encoding="utf-8")
    calls = []

    with pytest.raises(FileExistsError):
        module.download_sources(
            output,
            opener=lambda url: calls.append(url) or FakeResponse(b"new", url),
        )

    assert calls == []
    assert (output / "sources.json").read_text(encoding="utf-8") == "[]\n"


def test_download_force_activation_failure_restores_existing_suite(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.atomic_directory as atomic_directory

    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"
    _write_source_suite(output)
    before = _source_suite_bytes(output)
    real_rename_no_replace = atomic_directory._rename_no_replace

    def fail_staged_activation(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path.name.startswith(".sources.staging-")
            and destination_path == output
        ):
            raise OSError("injected activation failure")
        return real_rename_no_replace(source, destination)

    monkeypatch.setattr(
        atomic_directory,
        "_rename_no_replace",
        fail_staged_activation,
    )

    with pytest.raises(OSError, match="injected activation failure"):
        module.download_sources(
            output,
            force=True,
            opener=lambda url: FakeResponse(_gutenberg_text(url).encode(), url),
        )

    assert _source_suite_bytes(output) == before
    assert not list(tmp_path.glob(".sources.backup-*"))


def test_download_force_absent_activation_race_preserves_target_and_staging(
    tmp_path,
    monkeypatch,
):
    import kvbuffer.atomic_directory as atomic_directory

    module = load_script("download_glm52_sources.py")
    output = tmp_path / "sources"
    real_activate = module.activate_staged_directory
    real_lexists = atomic_directory.os.path.lexists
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
        module,
        "activate_staged_directory",
        activate_with_race,
    )
    monkeypatch.setattr(
        atomic_directory.os.path,
        "lexists",
        create_target_after_first_activation_check,
    )

    with pytest.raises(FileExistsError, match="recreated during activation"):
        module.download_sources(
            output,
            force=True,
            opener=lambda url: FakeResponse(_gutenberg_text(url).encode(), url),
        )

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    staged = list(tmp_path.glob(".sources.staging-*"))
    assert len(staged) == 1
    assert (staged[0] / "sources.json").is_file()
    assert not list(tmp_path.glob(".sources.backup-*"))


def test_generate_loads_fixed_sources_and_pins_official_tokenizer(tmp_path, monkeypatch, capsys):
    module = load_script("generate_glm52_dataset.py")
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    records = []
    for source in GLM52_DIALOGUE_SOURCES:
        path = source_dir / f"{source.source_id}.txt"
        body = _gutenberg_text(source.source_id)
        path.write_text(body, encoding="utf-8")
        records.append(
            {
                "source_id": source.source_id,
                "ebook_id": source.ebook_id,
                "title": source.title,
                "author": source.author,
                "url": source.url,
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
                "license": source.license,
                "final_url": source.url,
            }
        )
    (source_dir / "sources.json").write_text(json.dumps(records), encoding="utf-8")
    captured = {}

    class Adapter:
        model_id = "zai-org/GLM-5.2"
        revision = "f6142f127a14b58dc602592e996cd7d8ff139351"

        @classmethod
        def from_pretrained(cls, **kwargs):
            captured.update(kwargs)
            return cls()

    def fake_build(output, **kwargs):
        captured["segments"] = kwargs["segments"]
        captured["source_records"] = kwargs["source_records"]
        return {
            "dataset_id": "fixture",
            "files": {"manifest": "manifest.json", "overlap_report": "overlap_report.json"},
            "kv": {"shape": [1, 576]},
        }

    monkeypatch.setattr(module, "HfTokenizerAdapter", Adapter)
    monkeypatch.setattr(module, "build_glm52_dataset", fake_build)
    monkeypatch.setattr(sys, "argv", ["generate", "--source-dir", str(source_dir), "--output", str(tmp_path / "out")])

    assert module.main() == 0
    assert captured["model_id"] == "zai-org/GLM-5.2"
    assert captured["revision"] == "f6142f127a14b58dc602592e996cd7d8ff139351"
    assert captured["use_fast"] is True
    assert [segment.conversation_id for segment in captured["segments"]] == [0, 1, 2, 3]
    assert captured["source_records"] == records
    assert json.loads(capsys.readouterr().out)["dataset_id"] == "fixture"


def test_generate_rejects_source_record_extra_keys_and_unsafe_paths(tmp_path):
    module = load_script("generate_glm52_dataset.py")
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    records = []
    for source in GLM52_DIALOGUE_SOURCES:
        body = _gutenberg_text(source.source_id).encode("utf-8")
        (source_dir / f"{source.source_id}.txt").write_bytes(body)
        records.append(_source_record(source, body))
    records[0]["unexpected"] = True
    (source_dir / "sources.json").write_text(json.dumps(records), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected"):
        module.load_sources(source_dir)

    records[0].pop("unexpected")
    records[0]["file"] = "../escape.txt"
    (source_dir / "sources.json").write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="file"):
        module.load_sources(source_dir)

    records[0]["file"] = f"{GLM52_DIALOGUE_SOURCES[0].source_id}.txt"
    external = tmp_path / "external.txt"
    external.write_text(_gutenberg_text("external"), encoding="utf-8")
    (source_dir / records[0]["file"]).unlink()
    (source_dir / records[0]["file"]).symlink_to(external)
    (source_dir / "sources.json").write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="symlink"):
        module.load_sources(source_dir)


def test_validate_default_report_preserves_hashed_bytes(tmp_path, monkeypatch, capsys):
    module = load_script("validate_dataset.py")
    dataset = _build_v2_fixture(tmp_path / "dataset")
    before = (dataset / "overlap_report.json").read_bytes()
    monkeypatch.setattr(sys, "argv", ["validate", "--dataset", str(dataset)])

    assert module.main() == 0
    assert (dataset / "overlap_report.json").read_bytes() == before
    with DatasetReader(dataset):
        pass
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_independent_validator_rejects_non_finite_bf16_with_refreshed_hash(
    tmp_path,
):
    module = load_script("validate_dataset.py")
    dataset = _build_v2_fixture(tmp_path / "dataset")
    kv_path = dataset / "kv_cache.bf16"
    mmap = np.memmap(kv_path, dtype=np.uint16, mode="r+", shape=(2048, 576))
    mmap[0, 0] = np.uint16(0x7FC0)
    mmap.flush()
    del mmap
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["file_hashes"]["kv_cache.bf16"] = hashlib.sha256(
        kv_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="BF16 KV contains 1 non-finite"):
        module.validate(dataset)


@pytest.mark.parametrize(
    "relative_output",
    [
        "extra-report.json",
        "tokens.npy",
        "nested/../extra-report.json",
    ],
)
def test_validate_rejects_explicit_report_output_inside_dataset(
    tmp_path,
    monkeypatch,
    capsys,
    relative_output,
):
    module = load_script("validate_dataset.py")
    dataset = _build_v2_fixture(tmp_path / "dataset")
    before = {
        path.relative_to(dataset).as_posix(): path.read_bytes()
        for path in dataset.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--dataset",
            str(dataset),
            "--report-output",
            str(dataset / relative_output),
        ],
    )

    assert module.main() == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    after = {
        path.relative_to(dataset).as_posix(): path.read_bytes()
        for path in dataset.rglob("*")
        if path.is_file()
    }
    assert after == before
    with DatasetReader(dataset):
        pass


def test_validate_external_report_and_invalid_trace_exit_two(tmp_path, monkeypatch, capsys):
    module = load_script("validate_dataset.py")
    dataset = _build_v2_fixture(tmp_path / "dataset")
    external = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["validate", "--dataset", str(dataset), "--report-output", str(external)])

    assert module.main() == 0
    assert json.loads(external.read_text(encoding="utf-8"))["ok"] is True
    capsys.readouterr()
    monkeypatch.setattr(module, "analyze_overlap_trace", lambda *args, **kwargs: {"ok": False})
    monkeypatch.setattr(sys, "argv", ["validate", "--dataset", str(dataset), "--report-output", str(external)])
    assert module.main() == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_validate_external_report_output_is_atomic(tmp_path, monkeypatch):
    module = load_script("validate_dataset.py")
    dataset = _build_v2_fixture(tmp_path / "dataset")
    external = tmp_path / "report.json"
    real_replace = module.os.replace

    def fail_report_replace(source, destination):
        if Path(destination) == external:
            raise OSError("injected report activation failure")
        return real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_report_replace)
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate", "--dataset", str(dataset), "--report-output", str(external)],
    )

    assert module.main() == 2
    assert not external.exists()


def test_inspect_token_preserves_v1_and_adds_v2_metadata(tmp_path, monkeypatch, capsys):
    import scripts.inspect_token as inspect_token

    v1 = tmp_path / "v1"
    subprocess.run(
        [sys.executable, "scripts/generate_dataset.py", "--preset", "tiny", "--output", str(v1)],
        check=True,
    )
    monkeypatch.setattr(sys, "argv", ["inspect", "--dataset", str(v1), "--position", "0"])
    assert inspect_token.main() == 0
    old = json.loads(capsys.readouterr().out)
    assert "piece" not in old
    dataset = _build_v2_fixture(tmp_path / "v2")
    monkeypatch.setattr(sys, "argv", ["inspect", "--dataset", str(dataset), "--position", "0"])
    assert inspect_token.main() == 0
    current = json.loads(capsys.readouterr().out)
    assert {"piece", "speaker", "source_title", "logical_kv_dtype"} <= current.keys()
    assert current["logical_kv_dtype"] == "bfloat16"


def test_build_script_runs_download_generate_and_validate():
    script = ROOT / "scripts" / "build_glm52_overlap_dataset.sh"
    content = script.read_text(encoding="utf-8")

    assert os.access(script, os.X_OK)
    assert "download_glm52_sources.py" in content
    assert "check_glm52_build_env.py" in content
    assert "generate_glm52_dataset.py" in content
    assert "validate_dataset.py" in content
    assert "python3.12" in content or "sys.version_info" in content
    assert "HF_HUB_OFFLINE=1" in content


def test_build_script_uses_absolute_paths_from_arbitrary_cwd(tmp_path):
    script = ROOT / "scripts" / "build_glm52_overlap_dataset.sh"
    fake_python = tmp_path / "fake-python"
    log = tmp_path / "calls.jsonl"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$PWD|$*\" >> \"$LOG\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(fake_python),
        "LOG": str(log),
        "SOURCE_DIR": str(tmp_path / "sources"),
        "OUTPUT": str(tmp_path / "dataset"),
    }

    subprocess.run(
        [str(script)],
        cwd="/tmp",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 4
    expected_cwd = str(Path("/tmp").resolve())
    assert all(line.startswith(f"{expected_cwd}|") for line in calls)
    assert str(ROOT / "scripts" / "download_glm52_sources.py") in calls[1]
    assert str(ROOT / "scripts" / "generate_glm52_dataset.py") in calls[2]
    assert str(ROOT / "scripts" / "validate_dataset.py") in calls[3]


def test_build_script_resolves_relative_python_from_repo_root(tmp_path):
    source_script = ROOT / "scripts" / "build_glm52_overlap_dataset.sh"
    fake_root = tmp_path / "repo"
    script = fake_root / "scripts" / "build_glm52_overlap_dataset.sh"
    script.parent.mkdir(parents=True)
    script.write_text(source_script.read_text(encoding="utf-8"), encoding="utf-8")
    script.chmod(0o755)
    fake_python = fake_root / ".venv" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    log = tmp_path / "calls.jsonl"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$LOG\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": ".venv/bin/python",
        "LOG": str(log),
        "SOURCE_DIR": str(tmp_path / "sources"),
        "OUTPUT": str(tmp_path / "dataset"),
    }

    subprocess.run(
        [str(script)],
        cwd="/tmp",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 4
    assert str(fake_root / "scripts" / "download_glm52_sources.py") in calls[1]
    assert str(fake_root / "scripts" / "generate_glm52_dataset.py") in calls[2]
    assert str(fake_root / "scripts" / "validate_dataset.py") in calls[3]


def test_build_script_offline_force_skips_download_and_preserves_sources(tmp_path):
    script = ROOT / "scripts" / "build_glm52_overlap_dataset.sh"
    fake_python = tmp_path / "fake-python"
    log = tmp_path / "calls.jsonl"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s|%s\\n' \"${HF_HUB_OFFLINE:-}\" \"$*\" >> \"$LOG\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    (source_dir / "sources.json").write_text("[]\n", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHON": str(fake_python),
        "LOG": str(log),
        "SOURCE_DIR": str(source_dir),
        "OUTPUT": str(tmp_path / "dataset"),
        "OFFLINE": "1",
        "FORCE": "1",
    }

    subprocess.run(
        [str(script)],
        cwd="/tmp",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3
    assert all(line.startswith("1|") for line in calls)
    assert not any("download_glm52_sources.py" in line for line in calls)
    generate_call = next(
        line for line in calls if "generate_glm52_dataset.py" in line
    )
    assert " --force" in generate_call
