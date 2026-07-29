import numpy as np
import pytest

from kvbuffer.bfloat16 import bf16_bits_to_float32
from kvbuffer.config import deepseek_v3_mla_profile
from kvbuffer.config import glm52_dsa_profile
from kvbuffer.kv import create_kv_memmap, open_kv_memmap


def test_kv_memmap_has_expected_shape_dtype_and_determinism(tmp_path):
    profile = deepseek_v3_mla_profile()
    tokens = np.array([11, 22, 33, 44], dtype=np.uint32)
    path = tmp_path / "kv_cache.dat"

    create_kv_memmap(path, tokens=tokens, profile=profile, seed=9, chunk_size=2)
    first = open_kv_memmap(path, seq_len=4, kv_width=profile.kv_width)
    first_row = np.array(first[2], copy=True)

    create_kv_memmap(path, tokens=tokens, profile=profile, seed=9, chunk_size=2)
    second = open_kv_memmap(path, seq_len=4, kv_width=profile.kv_width)

    assert second.shape == (4, 576)
    assert second.dtype == np.float16
    np.testing.assert_array_equal(first_row, second[2])


def test_open_kv_memmap_rejects_trailing_bytes(tmp_path):
    profile = deepseek_v3_mla_profile()
    tokens = np.array([11, 22, 33, 44], dtype=np.uint32)
    path = tmp_path / "kv_cache.dat"

    create_kv_memmap(path, tokens=tokens, profile=profile, seed=9, chunk_size=2)
    with path.open("ab") as handle:
        handle.write(b"extra")

    with pytest.raises(ValueError, match="kv_cache size"):
        open_kv_memmap(path, seq_len=4, kv_width=profile.kv_width)


def test_glm52_kv_memmap_uses_raw_bfloat16_storage(tmp_path):
    profile = glm52_dsa_profile()
    tokens = np.arange(8, dtype=np.uint32)
    path = tmp_path / "kv_cache.bf16"

    create_kv_memmap(path, tokens=tokens, profile=profile, seed=7, chunk_size=4)
    mmap = open_kv_memmap(
        path,
        seq_len=8,
        kv_width=profile.kv_width,
        logical_dtype="bfloat16",
    )

    assert mmap.shape == (8, 576)
    assert mmap.dtype == np.uint16
    assert path.stat().st_size == 8 * 576 * 2
    assert np.isfinite(bf16_bits_to_float32(np.asarray(mmap))).all()
