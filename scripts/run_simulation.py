from __future__ import annotations

import argparse
import json

from kvbuffer.backends.cpu import CpuKvBuffer
from kvbuffer.backends.torch_npu import TorchNpuKvBuffer
from kvbuffer.dataset import DatasetReader
from kvbuffer.simulator import simulate_trace, simulate_trace_with_backend


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NPU buffer simulation")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--policy",
        choices=["lru", "lfu", "fifo", "random", "oracle_next_use"],
        default="lru",
    )
    parser.add_argument("--buffer-size", required=True, type=int)
    parser.add_argument(
        "--backend",
        choices=["metrics", "cpu", "torch_npu"],
        default="metrics",
        help=(
            "metrics uses the original fast CPU hit/miss simulator; "
            "cpu and torch_npu perform real slot loading through a backend"
        ),
    )
    parser.add_argument(
        "--device",
        default="npu:0",
        help="torch_npu device used when --backend torch_npu",
    )
    args = parser.parse_args()

    with DatasetReader(args.dataset) as reader:
        positions = reader.requests["positions"]
        kv_bytes_per_token = reader.model_profile.kv_width * 2
        if args.backend == "metrics":
            metrics = simulate_trace(
                positions=positions,
                buffer_size=args.buffer_size,
                policy_name=args.policy,
                kv_bytes_per_token=kv_bytes_per_token,
                seed=reader.preset.seed,
            )
        else:
            trace_positions = positions if args.policy == "oracle_next_use" else ()
            if args.backend == "cpu":
                backend = CpuKvBuffer(
                    kv_cache=reader.kv_cache,
                    buffer_size=args.buffer_size,
                    policy_name=args.policy,
                    seed=reader.preset.seed,
                    trace_positions=trace_positions,
                )
            else:
                backend = TorchNpuKvBuffer(
                    kv_cache=reader.kv_cache,
                    buffer_size=args.buffer_size,
                    policy_name=args.policy,
                    seed=reader.preset.seed,
                    device=args.device,
                    trace_positions=trace_positions,
                    logical_dtype=reader.logical_dtype,
                )
            metrics = simulate_trace_with_backend(
                positions=positions,
                backend=backend,
                kv_bytes_per_token=kv_bytes_per_token,
            )
        metrics["backend"] = args.backend
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
