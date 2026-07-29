from kvbuffer.dialogue import generate_dialogue_segments, segments_from_source_text


def test_dialogue_generator_is_reproducible():
    first = generate_dialogue_segments(segment_count=12, seed=7)
    second = generate_dialogue_segments(segment_count=12, seed=7)

    assert first == second
    assert len(first) == 12


def test_dialogue_contains_roles_code_and_chinese_text():
    segments = generate_dialogue_segments(segment_count=24, seed=3)
    roles = {segment.role for segment in segments}
    joined = "\n".join(segment.text for segment in segments)

    assert roles <= {"system", "user", "assistant"}
    assert {"system", "user", "assistant"}.issubset(roles)
    assert "```python" in joined
    assert "KV cache" in joined
    assert "中文" in joined or "延迟" in joined


def test_single_segment_dialogue_contains_code_block():
    segments = generate_dialogue_segments(segment_count=1, seed=13)
    joined = "\n".join(segment.text for segment in segments)

    assert "```python" in joined


def test_segments_from_source_text_parses_public_domain_play_dialogue():
    source = """
*** START OF THE PROJECT GUTENBERG EBOOK 844 ***
FIRST ACT

ALGERNON. Did you hear what I was playing, Lane?

LANE. I didn’t think it polite to listen, sir.

ALGERNON. I’m sorry for that, for your sake.
*** END OF THE PROJECT GUTENBERG EBOOK 844 ***
"""

    segments = segments_from_source_text(source, source_name="earnest", source_kind="play")

    assert [segment.role for segment in segments] == ["ALGERNON", "LANE", "ALGERNON"]
    assert segments[0].text == "Did you hear what I was playing, Lane?"
    assert segments[1].conversation_id == 0
    assert segments[2].turn_id == 2


def test_segments_from_source_text_falls_back_to_paragraphs():
    source = """
Chapter 1

The room was quiet, and nobody spoke for a minute.

Then she said that the train had already gone.
"""

    segments = segments_from_source_text(source, source_name="novel", source_kind="paragraphs")

    assert [segment.role for segment in segments] == ["text", "text", "text"]
    assert segments[1].text.startswith("The room was quiet")
