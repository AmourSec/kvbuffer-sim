from __future__ import annotations

import argparse
from importlib import metadata
import json
import sys
from typing import Mapping


REQUIRED_PYTHON = (3, 12)
REQUIRED_PACKAGES = {
    "numpy": "2.5.0",
    "transformers": "5.12.0",
}


def validate_build_environment(
    *,
    python_version: tuple[int, int] | None = None,
    installed_versions: Mapping[str, str] | None = None,
) -> dict[str, object]:
    actual_python = python_version or sys.version_info[:2]
    if actual_python != REQUIRED_PYTHON:
        raise RuntimeError(
            "formal GLM-5.2 build requires Python 3.12; "
            f"found {actual_python[0]}.{actual_python[1]}"
        )

    actual_packages: dict[str, str] = {}
    for package, required_version in REQUIRED_PACKAGES.items():
        try:
            actual_version = (
                installed_versions[package]
                if installed_versions is not None
                else metadata.version(package)
            )
        except (KeyError, metadata.PackageNotFoundError) as exc:
            raise RuntimeError(
                f"formal GLM-5.2 build requires {package}=={required_version}; "
                "package is not installed"
            ) from exc
        if actual_version != required_version:
            raise RuntimeError(
                f"formal GLM-5.2 build requires {package}=={required_version}; "
                f"found {actual_version}"
            )
        actual_packages[package] = actual_version

    return {
        "ok": True,
        "python": f"{actual_python[0]}.{actual_python[1]}",
        "packages": actual_packages,
    }


def main() -> int:
    argparse.ArgumentParser(
        description="Check the pinned formal GLM-5.2 artifact build environment"
    ).parse_args()
    try:
        result = validate_build_environment()
    except RuntimeError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
