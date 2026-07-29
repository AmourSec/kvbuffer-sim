from __future__ import annotations

import argparse
import json

from kvbuffer.dataset import DatasetReader


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect token metadata and KV shape")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--position", required=True, type=int)
    args = parser.parse_args()

    with DatasetReader(args.dataset) as reader:
        record = reader.token_record(args.position)
        record["kv_shape"] = list(reader.kv(args.position).shape)
        if reader.schema_version == 2:
            record.update(
                {
                    "piece": record["piece"],
                    "speaker": record["speaker"],
                    "source_title": record["source_title"],
                    "logical_kv_dtype": reader.logical_dtype,
                }
            )
    print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
