from kvbuffer.config import deepseek_v3_mla_profile
from kvbuffer.tokenizer import LocalTokenizer


def test_tokenizer_is_deterministic_for_repeated_input():
    tokenizer = LocalTokenizer(vocab_size=deepseek_v3_mla_profile().vocab_size)
    text = "KV cache 优化: load token_id=42 from DDR.\n"

    first = tokenizer.encode(text)
    second = tokenizer.encode(text)

    assert first == second
    assert all(isinstance(token_id, int) for token_id in first)
    assert all(0 <= token_id < tokenizer.vocab_size for token_id in first)


def test_tokenizer_returns_offsets_for_debug_lookup():
    tokenizer = LocalTokenizer(vocab_size=1024)
    encoded = tokenizer.encode_with_offsets("abc 中文 123")

    pieces = [item.piece for item in encoded]
    offsets_by_piece = {item.piece: (item.start, item.end) for item in encoded}

    assert "abc" in pieces
    assert "中" in pieces
    assert "文" in pieces
    assert "123" in pieces
    assert offsets_by_piece["abc"] == (0, 3)
    assert offsets_by_piece["中"] == (4, 5)
    assert offsets_by_piece["文"] == (5, 6)
    assert offsets_by_piece["123"] == (7, 10)


def test_decode_debug_joins_token_pieces():
    tokenizer = LocalTokenizer(vocab_size=1024)
    encoded = tokenizer.encode_with_offsets("alpha beta")

    assert tokenizer.decode_debug(encoded) == "alpha beta"
