from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvbuffer.config import deepseek_v3_mla_profile, get_preset
from kvbuffer.dataset import generate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate KV buffer experiment dataset")
    parser.add_argument("--preset", choices=["tiny", "full"], default="tiny")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--source-text",
        help="Optional UTF-8 text file used instead of synthetic dialogue templates",
    )
    parser.add_argument(
        "--source-kind",
        choices=["auto", "play", "paragraphs"],
        default="auto",
        help="How to split --source-text into token-indexed text segments",
    )
    args = parser.parse_args()

    manifest = generate_dataset(
        Path(args.output),
        preset=get_preset(args.preset),
        profile=deepseek_v3_mla_profile(),
        source_text=args.source_text,
        source_kind=args.source_kind,
    )
    print(
        json.dumps(
            {
                "manifest": str(Path(args.output) / "manifest.json"),
                "preset": manifest["preset"]["name"],
                "source_kind": manifest["source"]["kind"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
