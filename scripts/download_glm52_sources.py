from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable
from urllib.request import urlopen

from kvbuffer.atomic_directory import (
    DirectoryActivationConflictError,
    DirectoryActivationCommittedError,
    DirectoryRecoveryError,
    activate_staged_directory,
    new_owned_directory,
    prepare_output,
    release_output_reservation,
    remove_owned_path,
)
from kvbuffer.glm52_text import GLM52_DIALOGUE_SOURCES, PublicTextSource


def _source_filename(source: PublicTextSource) -> str:
    return f"{source.source_id}.txt"


def _decode_utf8(body: bytes) -> str:
    try:
        return body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("source response is not valid UTF-8 or UTF-8-SIG") from exc


def download_sources(
    output_dir: Path,
    *,
    force: bool = False,
    opener: Callable[..., Any] = urlopen,
) -> list[dict[str, Any]]:
    """Download the four canonical sources and publish them as one directory set."""
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_state = prepare_output(output_dir, force)
    try:
        staging = new_owned_directory(
            output_dir.parent,
            f".{output_dir.name}.staging-",
        )
    except Exception:
        release_output_reservation(output_dir, output_state)
        raise

    records: list[dict[str, Any]] = []
    try:
        for source in GLM52_DIALOGUE_SOURCES:
            path = staging / _source_filename(source)
            with opener(source.url) as response:
                text = _decode_utf8(response.read())
                final_url = str(response.geturl())
            encoded = text.encode("utf-8")
            path.write_bytes(encoded)
            records.append(
                {
                    "source_id": source.source_id,
                    "ebook_id": source.ebook_id,
                    "title": source.title,
                    "author": source.author,
                    "url": source.url,
                    "final_url": final_url,
                    "file": path.name,
                    "bytes": len(encoded),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "license": source.license,
                }
            )

        (staging / "sources.json").write_bytes(
            (json.dumps(records, indent=2, ensure_ascii=False) + "\n").encode(
                "utf-8"
            )
        )
        activate_staged_directory(staging, output_dir, output_state)
        return records
    except (
        DirectoryActivationCommittedError,
        DirectoryActivationConflictError,
        DirectoryRecoveryError,
    ):
        raise
    except Exception:
        remove_owned_path(staging)
        release_output_reservation(output_dir, output_state)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download canonical GLM-5.2 dialogue sources")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sources/glm52-dialogue"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    records = download_sources(args.output_dir, force=args.force)
    print(json.dumps({
        "source_count": len(records),
        "output_dir": str(args.output_dir),
        "manifest": str(args.output_dir / "sources.json"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
