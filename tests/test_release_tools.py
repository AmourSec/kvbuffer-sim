from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest


ROOT = Path(__file__).parents[1]


def load_release_module():
    path = ROOT / "scripts" / "package_glm52_release.py"
    spec = importlib.util.spec_from_file_location("package_glm52_release", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_apply_helper_applies_patch_and_repairs_shell_modes(tmp_path):
    target = tmp_path / "baseline"
    (target / "scripts").mkdir(parents=True)
    patch_path = tmp_path / "changes.patch"
    patch_path.write_text(
        "--- /dev/null\n"
        "+++ b/scripts/run_910c_smoke.sh\n"
        "@@ -0,0 +1,2 @@\n"
        "+#!/usr/bin/env bash\n"
        "+echo formal-smoke\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "apply_glm52_patch.py"),
            "--patch",
            str(patch_path),
            "--target",
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    script = target / "scripts" / "run_910c_smoke.sh"
    assert script.read_text(encoding="utf-8").endswith("echo formal-smoke\n")
    assert os.access(script, os.X_OK)
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["executable_paths"] == ["scripts/run_910c_smoke.sh"]


def test_release_archive_is_deterministic_portable_and_allowlisted(tmp_path):
    module = load_release_module()
    root = tmp_path / "root"
    (root / "scripts").mkdir(parents=True)
    (root / "README.md").write_text("release\n", encoding="utf-8")
    (root / "scripts" / "run_910c_smoke.sh").write_text(
        "#!/usr/bin/env bash\nexit 0\n",
        encoding="utf-8",
    )
    (root / "._README.md").write_text("appledouble", encoding="utf-8")
    payload_paths = (
        "README.md",
        "scripts/run_910c_smoke.sh",
    )
    first = tmp_path / "first" / "release.tar.gz"
    second = tmp_path / "second" / "release.tar.gz"

    first_inventory = module.build_release_archive(
        root=root,
        output=first,
        payload_paths=payload_paths,
        archive_prefix="bundle",
    )
    second_inventory = module.build_release_archive(
        root=root,
        output=second,
        payload_paths=payload_paths,
        archive_prefix="bundle",
    )

    assert first.read_bytes() == second.read_bytes()
    assert first_inventory == second_inventory
    assert first_inventory["sha256"] == second_inventory["sha256"]
    inspected = module.inspect_portable_archive(
        first,
        required_entries={
            "bundle/README.md",
            "bundle/scripts/run_910c_smoke.sh",
        },
    )
    names = [member["name"] for member in inspected["members"]]
    assert not any(
        component.startswith("._")
        for name in names
        for component in Path(name).parts
    )
    script = next(
        member
        for member in inspected["members"]
        if member["name"] == "bundle/scripts/run_910c_smoke.sh"
    )
    assert script["mode"] == "0755"


def test_release_archive_rejects_allowlisted_symlink(tmp_path):
    module = load_release_module()
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external"
    external.write_text("outside", encoding="utf-8")
    (root / "README.md").symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        module.build_release_archive(
            root=root,
            output=tmp_path / "release.tar.gz",
            payload_paths=("README.md",),
            archive_prefix="bundle",
        )


def test_production_payload_uses_git_friendly_kv_cache_shards():
    module = load_release_module()

    payload_paths = set(module.production_payload_paths(ROOT))

    assert "datasets/glm52-128k-overlap/kv_cache.bf16" not in payload_paths
    assert (
        "datasets/glm52-128k-overlap/kv_cache.bf16.parts/"
        "kv_cache.bf16.part-00000"
    ) in payload_paths
    assert (
        "datasets/glm52-128k-overlap/kv_cache.bf16.parts/"
        "kv_cache.bf16.part-00001"
    ) in payload_paths
    assert "scripts/materialize_kv_cache.py" in payload_paths


def test_portable_archive_inspection_rejects_unallowlisted_regular_file(
    tmp_path,
):
    module = load_release_module()
    root = tmp_path / "root"
    root.mkdir()
    (root / "README.md").write_text("required\n", encoding="utf-8")
    (root / "extra.txt").write_text("unexpected\n", encoding="utf-8")
    archive = tmp_path / "release.tar.gz"
    module.build_release_archive(
        root=root,
        output=archive,
        payload_paths=("README.md", "extra.txt"),
        archive_prefix="bundle",
    )

    with pytest.raises(ValueError, match="unexpected"):
        module.inspect_portable_archive(
            archive,
            required_entries={"bundle/README.md"},
        )


@pytest.mark.parametrize("malicious_kind", ["traversal", "symlink", "hardlink"])
def test_portable_archive_inspection_rejects_unsafe_members(
    tmp_path,
    malicious_kind,
):
    module = load_release_module()
    archive = tmp_path / "malicious.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        if malicious_kind == "traversal":
            info = tarfile.TarInfo("bundle/../escape")
            body = b"escape"
            info.size = len(body)
            handle.addfile(info, io.BytesIO(body))
        else:
            info = tarfile.TarInfo(f"bundle/{malicious_kind}")
            info.type = (
                tarfile.SYMTYPE
                if malicious_kind == "symlink"
                else tarfile.LNKTYPE
            )
            info.linkname = "bundle/README.md"
            handle.addfile(info)

    with pytest.raises(ValueError, match="unsafe|link"):
        module.inspect_portable_archive(archive, required_entries=set())


def test_extracted_release_gate_runs_full_pytest_and_validator(
    tmp_path,
    monkeypatch,
):
    module = load_release_module()
    extracted_root = tmp_path / "bundle"
    (extracted_root / "scripts").mkdir(parents=True)
    (extracted_root / "scripts" / "build_glm52_overlap_dataset.sh").write_text(
        "#!/usr/bin/env bash\n",
        encoding="utf-8",
    )
    (extracted_root / "scripts" / "run_910c_smoke.sh").write_text(
        "#!/usr/bin/env bash\n",
        encoding="utf-8",
    )
    for path in (
        extracted_root / "scripts" / "build_glm52_overlap_dataset.sh",
        extracted_root / "scripts" / "run_910c_smoke.sh",
    ):
        path.chmod(0o755)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    module.run_extracted_gate(
        extracted_root,
        python_executable=Path(sys.executable),
    )

    assert calls[0][0][:2] == [sys.executable, "-c"]
    assert "kvbuffer.__file__" in calls[0][0][2]
    assert calls[1][0] == [sys.executable, "-m", "pytest", "-q"]
    assert calls[2][0] == [
        sys.executable,
        "scripts/materialize_kv_cache.py",
        "--dataset",
        "datasets/glm52-128k-overlap",
    ]
    assert calls[3][0] == [
        sys.executable,
        "scripts/validate_dataset.py",
        "--dataset",
        "datasets/glm52-128k-overlap",
    ]
    assert all(call[1]["cwd"] == extracted_root for call in calls)
    assert all(
        call[1]["env"]["PYTHONPATH"] == str(extracted_root / "src")
        for call in calls
    )
    assert all(
        call[1]["env"]["PYTHONNOUSERSITE"] == "1"
        for call in calls
    )


def test_extracted_release_gate_ignores_conflicting_pythonpath(
    tmp_path,
    monkeypatch,
):
    module = load_release_module()
    extracted_root = tmp_path / "bundle"
    archive_package = extracted_root / "src" / "kvbuffer"
    archive_package.mkdir(parents=True)
    (archive_package / "__init__.py").write_text(
        'ORIGIN = "archive"\n',
        encoding="utf-8",
    )
    tests_dir = extracted_root / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_origin.py").write_text(
        "from pathlib import Path\n"
        "import kvbuffer\n\n"
        "def test_archive_package_origin():\n"
        '    assert kvbuffer.ORIGIN == "archive"\n'
        "    assert Path(kvbuffer.__file__).resolve().is_relative_to(\n"
        "        Path(__file__).parents[1] / 'src'\n"
        "    )\n",
        encoding="utf-8",
    )
    (extracted_root / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src"]\n',
        encoding="utf-8",
    )
    scripts_dir = extracted_root / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "validate_dataset.py").write_text(
        "from pathlib import Path\n"
        "import kvbuffer\n\n"
        'assert kvbuffer.ORIGIN == "archive"\n'
        "assert Path(kvbuffer.__file__).resolve().is_relative_to(\n"
        "    Path(__file__).parents[1] / 'src'\n"
        ")\n",
        encoding="utf-8",
    )
    (scripts_dir / "materialize_kv_cache.py").write_text(
        "#!/usr/bin/env python\n",
        encoding="utf-8",
    )
    for name in (
        "build_glm52_overlap_dataset.sh",
        "run_910c_smoke.sh",
    ):
        path = scripts_dir / name
        path.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        path.chmod(0o755)

    conflict_package = tmp_path / "conflict" / "kvbuffer"
    conflict_package.mkdir(parents=True)
    (conflict_package / "__init__.py").write_text(
        'ORIGIN = "conflict"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(conflict_package.parent))

    module.run_extracted_gate(
        extracted_root,
        python_executable=Path(sys.executable),
    )
