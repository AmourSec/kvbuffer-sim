from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Iterable


ARCHIVE_PREFIX = "kvbuffer_glm52_910c_bundle"
FIXED_MTIME = 0
PRODUCTION_FIXED_FILES = (
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "constraints/glm52-artifact.txt",
    "docs/superpowers/specs/2026-07-17-glm52-overlap-dataset-design.md",
    "docs/superpowers/plans/2026-07-17-glm52-overlap-dataset.md",
    "kvbuffer_glm52_changes.patch",
)
PRODUCTION_SOURCE_FILES = (
    "data/sources/glm52-dialogue/gutenberg-1524.txt",
    "data/sources/glm52-dialogue/gutenberg-2542.txt",
    "data/sources/glm52-dialogue/gutenberg-3825.txt",
    "data/sources/glm52-dialogue/gutenberg-844.txt",
    "data/sources/glm52-dialogue/sources.json",
)
PRODUCTION_DATASET_FILES = (
    "datasets/glm52-128k-overlap/corpus.txt",
    "datasets/glm52-128k-overlap/manifest.json",
    "datasets/glm52-128k-overlap/overlap_report.json",
    "datasets/glm52-128k-overlap/requests.npz",
    "datasets/glm52-128k-overlap/text.jsonl",
    "datasets/glm52-128k-overlap/token_index.npy",
    "datasets/glm52-128k-overlap/tokenizer/chat_template.jinja",
    "datasets/glm52-128k-overlap/tokenizer/tokenizer.json",
    "datasets/glm52-128k-overlap/tokenizer/tokenizer_config.json",
    "datasets/glm52-128k-overlap/tokens.npy",
)
GATE_EXECUTABLES = (
    "scripts/build_glm52_overlap_dataset.sh",
    "scripts/run_910c_smoke.sh",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_relative_path(value: str, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} is an unsafe path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or any(part.startswith("._") for part in path.parts)
        or any(part in {".DS_Store", "__pycache__", ".venv", ".pytest_cache"} for part in path.parts)
        or any(part.endswith(".egg-info") for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"{label} is an unsafe path: {value}")
    return path


def production_payload_paths(root: Path) -> tuple[str, ...]:
    paths = list(PRODUCTION_FIXED_FILES)
    paths.extend(
        path.relative_to(root).as_posix()
        for path in sorted((root / "src" / "kvbuffer").rglob("*.py"))
    )
    paths.extend(
        path.relative_to(root).as_posix()
        for path in sorted((root / "scripts").iterdir())
        if path.is_file() and path.suffix in {".py", ".sh"}
    )
    paths.extend(
        path.relative_to(root).as_posix()
        for path in sorted((root / "tests").glob("test_*.py"))
    )
    paths.extend(
        path.relative_to(root).as_posix()
        for path in sorted(
            (
                root
                / "datasets"
                / "glm52-128k-overlap"
                / "kv_cache.bf16.parts"
            ).glob("kv_cache.bf16.part-*")
        )
    )
    paths.extend(PRODUCTION_SOURCE_FILES)
    paths.extend(PRODUCTION_DATASET_FILES)
    return tuple(sorted(set(paths)))


def _source_file(root: Path, relative_path: str) -> Path:
    relative = _validate_relative_path(relative_path, "payload path")
    current = root
    for component in relative.parts:
        current /= component
        if current.is_symlink():
            raise ValueError(f"payload path traverses symlink: {relative_path}")
    try:
        metadata = current.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"required payload file is missing: {relative_path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"payload path is not a regular file: {relative_path}")
    try:
        current.resolve(strict=True).relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError(f"payload path escapes release root: {relative_path}") from exc
    return current


def _fixed_mode(name: str, *, directory: bool) -> int:
    if directory or name.endswith(".sh"):
        return 0o755
    return 0o644


def _tar_info(name: str, *, directory: bool, size: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    info.size = 0 if directory else size
    info.mode = _fixed_mode(name, directory=directory)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = FIXED_MTIME
    info.pax_headers = {}
    return info


def _archive_members(
    root: Path,
    payload_paths: Iterable[str],
    archive_prefix: str,
) -> tuple[list[str], dict[str, Path]]:
    prefix = _validate_relative_path(archive_prefix, "archive prefix")
    if len(prefix.parts) != 1:
        raise ValueError("archive prefix must be one safe path component")

    files: dict[str, Path] = {}
    directories = {archive_prefix}
    for relative_path in payload_paths:
        source = _source_file(root, relative_path)
        archive_name = f"{archive_prefix}/{relative_path}"
        if archive_name in files:
            raise ValueError(f"duplicate payload path: {relative_path}")
        files[archive_name] = source
        parent = PurePosixPath(archive_name).parent
        while parent.as_posix() != ".":
            directories.add(parent.as_posix())
            parent = parent.parent
    return sorted(directories), files


def build_release_archive(
    *,
    root: Path,
    output: Path,
    payload_paths: Iterable[str] | None = None,
    archive_prefix: str = ARCHIVE_PREFIX,
) -> dict[str, Any]:
    if root.is_symlink():
        raise ValueError("release root must not be a symlink")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("release root must be a directory")
    selected_paths = (
        production_payload_paths(root)
        if payload_paths is None
        else tuple(payload_paths)
    )
    directories, files = _archive_members(root, selected_paths, archive_prefix)

    output = output.resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.name}.",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as raw:
            temporary = Path(raw.name)
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                compresslevel=9,
                mtime=FIXED_MTIME,
            ) as compressed:
                with tarfile.open(
                    mode="w",
                    fileobj=compressed,
                    format=tarfile.GNU_FORMAT,
                ) as archive:
                    for name in sorted([*directories, *files]):
                        source = files.get(name)
                        if source is None:
                            archive.addfile(_tar_info(name, directory=True))
                        else:
                            info = _tar_info(
                                name,
                                directory=False,
                                size=source.stat().st_size,
                            )
                            with source.open("rb") as handle:
                                archive.addfile(info, handle)
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    inventory = inspect_portable_archive(
        output,
        required_entries={
            f"{archive_prefix}/{relative_path}"
            for relative_path in selected_paths
        },
    )
    inventory["archive"] = output.name
    return inventory


def _member_digest(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    extracted = archive.extractfile(member)
    if extracted is None:
        raise ValueError(f"cannot read regular archive member: {member.name}")
    digest = hashlib.sha256()
    for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def inspect_portable_archive(
    archive_path: Path,
    *,
    required_entries: set[str] | None = None,
) -> dict[str, Any]:
    archive_path = archive_path.resolve(strict=True)
    members_inventory: list[dict[str, Any]] = []
    names: list[str] = []
    seen: set[str] = set()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            _validate_relative_path(member.name, "archive member")
            if member.name in seen:
                raise ValueError(f"duplicate archive member: {member.name}")
            seen.add(member.name)
            if member.issym() or member.islnk():
                raise ValueError(f"archive contains unsafe link: {member.name}")
            if not member.isdir() and not member.isreg():
                raise ValueError(
                    f"archive contains unsafe member type: {member.name}"
                )
            expected_mode = _fixed_mode(
                member.name,
                directory=member.isdir(),
            )
            if (
                member.uid != 0
                or member.gid != 0
                or member.uname != ""
                or member.gname != ""
                or member.mtime != FIXED_MTIME
                or member.mode != expected_mode
            ):
                raise ValueError(
                    f"archive member metadata is not fixed: {member.name}"
                )
            names.append(member.name)
            members_inventory.append(
                {
                    "name": member.name,
                    "type": "directory" if member.isdir() else "file",
                    "size": member.size,
                    "mode": f"{member.mode:04o}",
                    "sha256": (
                        None
                        if member.isdir()
                        else _member_digest(archive, member)
                    ),
                }
            )
    if names != sorted(names):
        raise ValueError("archive members are not in deterministic order")
    if required_entries is not None:
        allowed_entries = set(required_entries)
        for required_entry in required_entries:
            parent = PurePosixPath(required_entry).parent
            while parent.as_posix() != ".":
                allowed_entries.add(parent.as_posix())
                parent = parent.parent
        missing = sorted(required_entries - seen)
        if missing:
            raise ValueError(
                "archive is missing required entries: " + ", ".join(missing)
            )
        unexpected = sorted(seen - allowed_entries)
        if unexpected:
            raise ValueError(
                "archive contains unexpected entries: "
                + ", ".join(unexpected)
            )
    return {
        "size": archive_path.stat().st_size,
        "sha256": _sha256_file(archive_path),
        "member_count": len(members_inventory),
        "members": members_inventory,
    }


def extract_portable_archive(
    archive_path: Path,
    destination: Path,
    *,
    required_entries: set[str] | None = None,
) -> Path:
    inventory = inspect_portable_archive(
        archive_path,
        required_entries=required_entries,
    )
    if destination.is_symlink():
        raise ValueError("extract destination must not be a symlink")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("extract destination must be absent or empty")
    destination.mkdir(parents=True, exist_ok=True)

    top_levels = {
        PurePosixPath(member["name"]).parts[0]
        for member in inventory["members"]
    }
    if len(top_levels) != 1:
        raise ValueError("archive must contain exactly one top-level directory")
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            target = destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                target.chmod(member.mode)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot extract archive member: {member.name}")
            with target.open("xb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            target.chmod(member.mode)
    return destination / next(iter(top_levels))


def run_extracted_gate(
    extracted_root: Path,
    *,
    python_executable: Path,
) -> None:
    for relative_path in GATE_EXECUTABLES:
        path = extracted_root / relative_path
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(
                f"release shell entrypoint is not executable: {relative_path}"
            )
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(extracted_root / "src"),
    }
    if not python_executable.is_file():
        raise ValueError(
            f"Python executable does not exist: {python_executable}"
        )
    python = str(python_executable.absolute())
    origin_check = (
        "from pathlib import Path; import kvbuffer; "
        "root = (Path.cwd() / 'src').resolve(); "
        "origin = Path(kvbuffer.__file__).resolve(); "
        "assert origin.is_relative_to(root), "
        "f'kvbuffer imported from {origin}; expected under {root}'"
    )
    subprocess.run(
        [python, "-c", origin_check],
        cwd=extracted_root,
        env=environment,
        check=True,
    )
    subprocess.run(
        [python, "-m", "pytest", "-q"],
        cwd=extracted_root,
        env=environment,
        check=True,
    )
    subprocess.run(
        [
            python,
            "scripts/materialize_kv_cache.py",
            "--dataset",
            "datasets/glm52-128k-overlap",
        ],
        cwd=extracted_root,
        env=environment,
        check=True,
    )
    subprocess.run(
        [
            python,
            "scripts/validate_dataset.py",
            "--dataset",
            "datasets/glm52-128k-overlap",
        ],
        cwd=extracted_root,
        env=environment,
        check=True,
    )


def _inventory_path(output: Path) -> Path:
    name = output.name
    if name.endswith(".tar.gz"):
        name = name[:-7]
    return output.with_name(f"{name}.inventory.json")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _required_production_entries() -> set[str]:
    root = Path(__file__).resolve().parents[1]
    return {
        f"{ARCHIVE_PREFIX}/{path}"
        for path in production_payload_paths(root)
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify the portable deterministic GLM-5.2 release"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    package_parser = subparsers.add_parser("package")
    package_parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    package_parser.add_argument(
        "--output",
        type=Path,
        default=Path("kvbuffer_glm52_910c_bundle.tar.gz"),
    )
    package_parser.add_argument("--inventory-output", type=Path)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--archive", type=Path, required=True)
    verify_parser.add_argument("--extract-dir", type=Path, required=True)
    verify_parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
    )
    verify_parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()

    if args.command == "package":
        inventory = build_release_archive(
            root=args.root,
            output=args.output,
        )
        inventory_output = args.inventory_output or _inventory_path(args.output)
        _write_json_atomic(inventory_output, inventory)
        print(
            json.dumps(
                {
                    "ok": True,
                    "archive": str(args.output.resolve()),
                    "size": inventory["size"],
                    "sha256": inventory["sha256"],
                    "member_count": inventory["member_count"],
                    "inventory": str(inventory_output.resolve()),
                },
                sort_keys=True,
            )
        )
        return 0

    required_entries = _required_production_entries()
    inventory = inspect_portable_archive(
        args.archive,
        required_entries=required_entries,
    )
    if args.inventory is not None:
        expected = json.loads(args.inventory.read_text(encoding="utf-8"))
        comparable = {
            key: expected[key]
            for key in ("size", "sha256", "member_count", "members")
        }
        if inventory != comparable:
            raise ValueError("archive inventory does not match inventory file")
    extracted_root = extract_portable_archive(
        args.archive,
        args.extract_dir,
        required_entries=required_entries,
    )
    run_extracted_gate(
        extracted_root,
        python_executable=args.python,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "archive": str(args.archive.resolve()),
                "sha256": inventory["sha256"],
                "member_count": inventory["member_count"],
                "extracted_root": str(extracted_root),
                "full_pytest": "passed",
                "validator": "passed",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
