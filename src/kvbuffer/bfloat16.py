from __future__ import annotations

import numpy as np


def float32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    raw = array.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((raw >> np.uint32(16)) & np.uint32(1))
    result = ((raw + rounding) >> np.uint32(16)).astype(np.uint16)
    is_nan = (
        (raw & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    ) & ((raw & np.uint32(0x007FFFFF)) != np.uint32(0))
    quiet_nan = (raw >> np.uint32(16)).astype(np.uint16) | np.uint16(0x0040)
    return np.where(is_nan, quiet_nan, result)


def bf16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    array = np.asarray(bits, dtype=np.uint16)
    raw = array.astype(np.uint32) << np.uint32(16)
    return raw.view(np.float32)


def analyze_bf16_finiteness(
    bits: np.ndarray,
    *,
    chunk_rows: int = 1024,
) -> dict[str, int | bool]:
    array = np.asarray(bits)
    if array.dtype != np.uint16:
        raise ValueError("BF16 storage must use uint16")
    if array.ndim < 1:
        raise ValueError("BF16 storage must have at least one dimension")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")

    non_finite_values = 0
    for start in range(0, array.shape[0], chunk_rows):
        chunk = array[start:start + chunk_rows]
        decoded = bf16_bits_to_float32(chunk)
        non_finite_values += int(np.count_nonzero(~np.isfinite(decoded)))

    total_values = int(array.size)
    return {
        "total_values": total_values,
        "finite_values": total_values - non_finite_values,
        "non_finite_values": non_finite_values,
        "all_finite": non_finite_values == 0,
    }


def assert_finite_bf16(report: dict[str, int | bool]) -> None:
    non_finite_values = report.get("non_finite_values")
    if (
        report.get("all_finite") is True
        and type(non_finite_values) is int
        and non_finite_values == 0
    ):
        return
    raise ValueError(
        f"BF16 KV contains {non_finite_values!r} non-finite values"
    )
