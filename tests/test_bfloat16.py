import numpy as np

from kvbuffer.bfloat16 import (
    analyze_bf16_finiteness,
    bf16_bits_to_float32,
    float32_to_bf16_bits,
)


def test_bfloat16_round_trip_preserves_expected_values():
    values = np.array([0.0, 1.0, -2.0, 0.25, np.pi], dtype=np.float32)

    bits = float32_to_bf16_bits(values)
    restored = bf16_bits_to_float32(bits)

    assert bits.dtype == np.uint16
    np.testing.assert_allclose(restored, values, rtol=8e-3, atol=1e-3)


def test_bfloat16_conversion_uses_round_to_nearest_even():
    bits = np.array([0x3F808000, 0x3F818000], dtype=np.uint32)
    values = bits.view(np.float32)

    result = float32_to_bf16_bits(values)

    np.testing.assert_array_equal(result, np.array([0x3F80, 0x3F82], dtype=np.uint16))


def test_bfloat16_conversion_preserves_special_value_classification_and_sign():
    bits = np.array(
        [
            0x7F800001,
            0xFF800001,
            0x7FC00000,
            0xFFC00000,
            0x7F800000,
            0xFF800000,
            0x00000000,
            0x80000000,
        ],
        dtype=np.uint32,
    )
    values = bits.view(np.float32)

    result = float32_to_bf16_bits(values)

    expected = np.array(
        [0x7FC0, 0xFFC0, 0x7FC0, 0xFFC0, 0x7F80, 0xFF80, 0x0000, 0x8000],
        dtype=np.uint16,
    )
    np.testing.assert_array_equal(result, expected)


def test_bfloat16_finite_analysis_counts_non_finite_values_in_chunks():
    bits = np.array(
        [
            [0x0000, 0x3F80],
            [0x7FC0, 0x7F80],
            [0xFF80, 0xBF80],
        ],
        dtype=np.uint16,
    )

    report = analyze_bf16_finiteness(bits, chunk_rows=1)

    assert report == {
        "total_values": 6,
        "finite_values": 3,
        "non_finite_values": 3,
        "all_finite": False,
    }
