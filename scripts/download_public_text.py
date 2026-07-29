from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen


PUBLIC_TEXT_SOURCES = {
    "earnest": {
        "title": "The Importance of Being Earnest",
        "author": "Oscar Wilde",
        "source_kind": "play",
        "url": "https://www.gutenberg.org/files/844/844-0.txt",
    },
    "pride": {
        "title": "Pride and Prejudice",
        "author": "Jane Austen",
        "source_kind": "paragraphs",
        "url": "https://www.gutenberg.org/files/1342/1342-0.txt",
    },
}


def download_source(source_id: str, output: Path) -> dict[str, str]:
    source = PUBLIC_TEXT_SOURCES[source_id]
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(source["url"], timeout=60) as response:
        content = response.read()
    output.write_bytes(content)
    return {
        "id": source_id,
        "title": source["title"],
        "author": source["author"],
        "source_kind": source["source_kind"],
        "url": source["url"],
        "output": str(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public-domain text sources")
    parser.add_argument("--list", action="store_true", help="List bundled public text sources")
    parser.add_argument("--source", choices=sorted(PUBLIC_TEXT_SOURCES), default="earnest")
    parser.add_argument(
        "--output",
        help="Output text file path; defaults to data/sources/<source>.txt",
    )
    args = parser.parse_args()

    if args.list:
        print(json.dumps(PUBLIC_TEXT_SOURCES, indent=2, sort_keys=True))
        return 0

    output = Path(args.output) if args.output else Path("data") / "sources" / f"{args.source}.txt"
    result = download_source(args.source, output)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
