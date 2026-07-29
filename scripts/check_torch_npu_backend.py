from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from kvbuffer.bfloat16 import float32_to_bf16_bits
from kvbuffer.backends.torch_npu import TorchNpuKvBuffer


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def run_check(
    device: str,
    buffer_size: int,
    topk: int,
    kv_width: int,
    dtype: str = "float16",
) -> tuple[int, dict[str, Any]]:
    if buffer_size <= 0:
        raise ValueError("buffer_size must be positive")
    if topk <= 0:
        raise ValueError("topk must be positive")
    if kv_width <= 0:
        raise ValueError("kv_width must be positive")
    if dtype not in {"float16", "bfloat16"}:
        raise ValueError(f"unsupported logical dtype: {dtype}")

    seq_len = max(buffer_size * 2, topk * 2, 16)
    if dtype == "bfloat16":
        kv_cache = float32_to_bf16_bits(
            np.arange(seq_len * kv_width, dtype=np.float32)
        ).reshape(seq_len, kv_width)
    else:
        kv_cache = np.arange(seq_len * kv_width, dtype=np.float16).reshape(
            seq_len, kv_width
        )
    try:
        backend = TorchNpuKvBuffer(
            kv_cache=kv_cache,
            buffer_size=buffer_size,
            policy_name="lru",
            seed=1,
            device=device,
            logical_dtype=dtype,
        )
    except RuntimeError as exc:
        return 2, {
            "ok": False,
            "backend": "torch_npu",
            "device": device,
            "stage": "runtime",
            "error": str(exc),
        }

    positions_np = np.arange(topk, dtype=np.int32)
    positions_npu = backend.prepare_positions(positions_np)
    first = backend.ensure_on_device(positions_npu)
    second = backend.ensure_on_device(positions_npu)
    expected_values = kv_cache[positions_np]
    if dtype == "bfloat16":
        first_values = (
            first.topk_kv.detach()
            .to("cpu")
            .view(backend.torch.uint16)
            .numpy()
        )
        second_values = (
            second.topk_kv.detach()
            .to("cpu")
            .view(backend.torch.uint16)
            .numpy()
        )
    else:
        first_values = first.topk_kv.detach().to("cpu").numpy()
        second_values = second.topk_kv.detach().to("cpu").numpy()
    first_values_match = np.array_equal(first_values, expected_values)
    second_values_match = np.array_equal(second_values, expected_values)

    ok = (
        first.misses == topk
        and first.hits == 0
        and second.hits == topk
        and second.misses == 0
        and tuple(first.topk_kv.shape) == (topk, kv_width)
        and (dtype != "bfloat16" or str(backend.kv_slots.dtype) == "torch.bfloat16")
        and first_values_match
        and second_values_match
    )
    return 0 if ok else 1, {
        "ok": ok,
        "backend": "torch_npu",
        "device": device,
        "dtype": dtype,
        "positions_device": str(positions_npu.device),
        "slot_indices_device": str(first.slot_indices.device),
        "kv_slots_device": str(backend.kv_slots.device),
        "kv_slots_shape": list(backend.kv_slots.shape),
        "topk_kv_shape": list(first.topk_kv.shape),
        "first_values_match": first_values_match,
        "second_values_match": second_values_match,
        "first": {
            "hits": first.hits,
            "misses": first.misses,
            "evictions": first.evictions,
            "slot_indices": first.slot_indices.detach().to("cpu").numpy(),
        },
        "second": {
            "hits": second.hits,
            "misses": second.misses,
            "evictions": second.evictions,
            "slot_indices": second.slot_indices.detach().to("cpu").numpy(),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check torch_npu KV buffer backend")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--buffer-size", type=int, default=8)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--kv-width", type=int, default=16)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    args = parser.parse_args()

    exit_code, payload = run_check(
        device=args.device,
        buffer_size=args.buffer_size,
        topk=args.topk,
        kv_width=args.kv_width,
        dtype=args.dtype,
    )
    print(json.dumps(payload, sort_keys=True, default=_json_default))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
