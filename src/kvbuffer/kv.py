from __future__ import annotations

from pathlib import Path

import numpy as np

from kvbuffer.bfloat16 import float32_to_bf16_bits
from kvbuffer.config import ModelProfile


def create_kv_memmap(
    path: str | Path,
    tokens: np.ndarray,
    profile: ModelProfile,
    seed: int,
    chunk_size: int = 1024,
) -> None:
    if tokens.ndim != 1:
        raise ValueError("tokens must be a 1-D array")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq_len = int(tokens.shape[0])
    kv_width = profile.kv_width
    if profile.dtype == "bfloat16":
        mmap = np.memmap(path, dtype=np.uint16, mode="w+", shape=(seq_len, kv_width))
        rng = np.random.Generator(np.random.PCG64(seed))
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            values = rng.standard_normal((end - start, kv_width), dtype=np.float32)
            values = np.clip(values * np.float32(0.25), -2.0, 2.0)
            mmap[start:end] = float32_to_bf16_bits(values)
        mmap.flush()
        return

    mmap = np.memmap(path, dtype=np.float16, mode="w+", shape=(seq_len, kv_width))
    columns = np.arange(kv_width, dtype=np.uint64)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        positions = np.arange(start, end, dtype=np.uint64)[:, None]
        token_values = tokens[start:end].astype(np.uint64)[:, None]
        raw = (
            positions * np.uint64(1_103_515_245)
            + token_values * np.uint64(12_345)
            + columns[None, :] * np.uint64(2_654_435_761)
            + np.uint64(seed)
        ) & np.uint64(0xFFFF)
        values = (raw.astype(np.float32) / 32768.0) - 1.0
        mmap[start:end, :] = values.astype(np.float16)

    mmap.flush()


def open_kv_memmap(
    path: str | Path,
    seq_len: int,
    kv_width: int,
    logical_dtype: str = "float16",
) -> np.memmap:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if kv_width <= 0:
        raise ValueError("kv_width must be positive")
    storage_dtype = np.uint16 if logical_dtype == "bfloat16" else np.float16
    if logical_dtype not in {"float16", "bfloat16"}:
        raise ValueError(f"unsupported logical dtype: {logical_dtype}")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    expected_bytes = seq_len * kv_width * np.dtype(storage_dtype).itemsize
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"kv_cache size {actual_bytes} bytes does not match expected {expected_bytes} bytes"
        )
    return np.memmap(path, dtype=storage_dtype, mode="r", shape=(seq_len, kv_width))
