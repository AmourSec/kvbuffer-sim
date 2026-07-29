from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any


EXECUTABLE_PATHS = (
    "scripts/build_glm52_overlap_dataset.sh",
    "scripts/run_910c_smoke.sh",
)


def apply_release_patch(patch_path: Path, target: Path) -> dict[str, Any]:
    if target.is_symlink():
        raise ValueError("patch target must not be a symlink")
    target = target.resolve(strict=True)
    if not target.is_dir():
        raise ValueError("patch target must be a directory")
    if patch_path.is_symlink():
        raise ValueError("patch file must not be a symlink")
    patch_path = patch_path.resolve(strict=True)
    if not patch_path.is_file():
        raise ValueError("patch path must be a regular file")

    completed = subprocess.run(
        [
            "patch",
            "--batch",
            "--forward",
            "-p1",
            "-i",
            str(patch_path),
        ],
        cwd=target,
        check=True,
        capture_output=True,
        text=True,
    )

    executable_paths: list[str] = []
    for relative_path in EXECUTABLE_PATHS:
        path = target / relative_path
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"executable path is not a regular file: {relative_path}"
            )
        path.chmod(path.stat().st_mode | 0o111)
        if not os.access(path, os.X_OK):
            raise RuntimeError(
                f"failed to set executable mode: {relative_path}"
            )
        executable_paths.append(relative_path)

    return {
        "ok": True,
        "patch": str(patch_path),
        "target": str(target),
        "executable_paths": executable_paths,
        "patch_stdout": completed.stdout,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply the portable GLM-5.2 release patch and repair modes"
    )
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload = apply_release_patch(args.patch, args.target)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
