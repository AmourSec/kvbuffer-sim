from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from kvbuffer.glm52_text import (
    PublicTextSource,
    SourceSegment,
    build_tokenized_corpus,
    parse_play_source,
)
from kvbuffer.hf_tokenizer import HfTokenizerAdapter
from kvbuffer.tokenizer import EncodedToken


class FakeFastTokenizer:
    is_fast = True
    vocab_size = 1000

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        pieces = text.split()
        offsets = []
        cursor = 0
        for piece in pieces:
            start = text.index(piece, cursor)
            offsets.append((start, start + len(piece)))
            cursor = start + len(piece)
        return {
            "input_ids": list(range(10, 10 + len(pieces))),
            "offset_mapping": offsets,
        }

    def save_pretrained(self, output):
        return (str(output),)


class ResultFastTokenizer(FakeFastTokenizer):
    def __init__(self, input_ids, offset_mapping):
        self.input_ids = input_ids
        self.offset_mapping = offset_mapping

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return {
            "input_ids": self.input_ids,
            "offset_mapping": self.offset_mapping,
        }


SOURCE = PublicTextSource(
    source_id="fixture",
    ebook_id=1,
    title="Fixture Play",
    author="Human Author",
    url="https://example.invalid/fixture.txt",
)


def test_hf_adapter_returns_ids_pieces_and_offsets():
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), model_id="fake", revision="r1")

    encoded = adapter.encode_with_offsets("ALGERNON: Good morning")

    assert [item.token_id for item in encoded] == [10, 11, 12]
    assert [item.piece for item in encoded] == ["ALGERNON:", "Good", "morning"]
    assert [(item.start, item.end) for item in encoded] == [(0, 9), (10, 14), (15, 22)]


@pytest.mark.parametrize(
    ("input_ids", "offset_mapping"),
    [
        (np.array([10, 11]), np.array([[0, 5], [6, 10]])),
        (np.array([[10, 11]]), np.array([[[0, 5], [6, 10]]])),
        ([[10, 11]], [[[0, 5], [6, 10]]]),
    ],
)
def test_hf_adapter_accepts_flat_or_single_batch_numpy_results(
    input_ids,
    offset_mapping,
):
    tokenizer = ResultFastTokenizer(input_ids, offset_mapping)

    encoded = HfTokenizerAdapter(tokenizer, "fake", "r1").encode_with_offsets(
        "alpha beta"
    )

    assert encoded == [
        EncodedToken(token_id=10, piece="alpha", start=0, end=5),
        EncodedToken(token_id=11, piece="beta", start=6, end=10),
    ]


@pytest.mark.parametrize(
    ("input_ids", "offset_mapping", "error"),
    [
        ([[10], [11]], [[[0, 1]], [[1, 2]]], "single sample"),
        ([[[10, 11]]], [[[0, 1], [1, 2]]], "input_ids"),
        ([10, 11], [[[0, 1], [1, 2]]], "offset_mapping"),
        ([10], [[0, 1], [1, 2]], "same number"),
        ([10], [[0]], "pair"),
        ([10], [[0, 0]], "0 <= start < end"),
        ([10], [[0, 4]], "0 <= start < end"),
        ([10], [[2, 1]], "0 <= start < end"),
        ([10, 11], [[1, 2], [0, 1]], "monotonic and non-overlapping"),
        ([10, 11], [[0, 2], [1, 3]], "monotonic and non-overlapping"),
        ([10], [[0.0, 1]], "integers"),
    ],
)
def test_hf_adapter_rejects_invalid_shapes_and_offsets(
    input_ids,
    offset_mapping,
    error,
):
    adapter = HfTokenizerAdapter(
        ResultFastTokenizer(input_ids, offset_mapping),
        "fake",
        "r1",
    )

    with pytest.raises(ValueError, match=error):
        adapter.encode_with_offsets("abc")


def test_hf_adapter_from_pretrained_passes_parameters_unchanged(monkeypatch):
    calls = []
    tokenizer = FakeFastTokenizer()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append((model_id, kwargs))
            return tokenizer

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )

    adapter = HfTokenizerAdapter.from_pretrained("injected/model", "injected-revision")

    assert calls == [
        (
            "injected/model",
            {"revision": "injected-revision", "use_fast": True},
        )
    ]
    assert adapter.tokenizer is tokenizer
    assert adapter.model_id == "injected/model"
    assert adapter.revision == "injected-revision"


def test_official_hf_adapter_exposes_canonical_model_vocab_capacity(monkeypatch):
    class OfficialTokenizer(FakeFastTokenizer):
        vocab_size = 154_820

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            return OfficialTokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )

    adapter = HfTokenizerAdapter.from_pretrained(
        "zai-org/GLM-5.2",
        "f6142f127a14b58dc602592e996cd7d8ff139351",
    )

    assert adapter.tokenizer.vocab_size == 154_820
    assert adapter.vocab_size == 154_880


def test_hf_adapter_does_not_import_transformers_until_loading(monkeypatch):
    real_import = builtins.__import__

    def reject_transformers(name, *args, **kwargs):
        if name == "transformers":
            raise AssertionError("transformers must not be imported for injected tokenizers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_transformers)

    assert HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1").vocab_size == 1000


def test_hf_adapter_rejects_slow_tokenizer():
    class SlowTokenizer(FakeFastTokenizer):
        is_fast = False

    with pytest.raises(ValueError, match="fast tokenizer"):
        HfTokenizerAdapter(SlowTokenizer(), "fake", "r1")


def test_play_parser_preserves_speakers_and_human_text():
    text = """
*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
ALGERNON. Did you hear what I was playing?
LANE. I did not think it polite to listen, sir.
*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
"""

    segments = parse_play_source(text, SOURCE, conversation_id=0)

    assert [(item.speaker, item.text) for item in segments] == [
        ("ALGERNON", "Did you hear what I was playing?"),
        ("LANE", "I did not think it polite to listen, sir."),
    ]
    assert [item.turn_id for item in segments] == [0, 1]


def test_play_parser_recognizes_known_honorifics_in_consecutive_cues():
    text = """
*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
MRS. PEARCE. Yes, sir.
MRS. HIGGINS [entering]
LANE. Ordinary cue.
DR. RANK. Good evening.
MRS. EYNSFORD HILL. How do you do?
*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
"""

    segments = parse_play_source(text, SOURCE, conversation_id=2)

    assert [(item.speaker, item.text) for item in segments] == [
        ("MRS. PEARCE", "Yes, sir."),
        ("MRS. HIGGINS", " [entering]"),
        ("LANE", "Ordinary cue."),
        ("DR. RANK", "Good evening."),
        ("MRS. EYNSFORD HILL", "How do you do?"),
    ]
    assert [item.turn_id for item in segments] == [0, 1, 2, 3, 4]


def test_play_parser_uses_blank_lines_as_paragraph_boundaries():
    text = """
*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
ALGERNON. First line.
Still speaking.

[She exits.]


ACT II

LANE: Returns.
Second line.
*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
"""

    segments = parse_play_source(text, SOURCE, conversation_id=7)

    assert [(item.speaker, item.text) for item in segments] == [
        ("ALGERNON", "First line.\nStill speaking."),
        ("STAGE", "[She exits.]"),
        ("STAGE", "ACT II"),
        ("LANE", "Returns.\nSecond line."),
    ]
    assert [item.turn_id for item in segments] == [0, 1, 2, 3]


def test_play_parser_marks_unmatched_lines_as_stage_without_deleting_text():
    unmatched = "[Thunder. A door opens.]"
    text = (
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
        f"{unmatched}\n\n"
        "Ham. The rest is silence.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***"
    )

    segments = parse_play_source(text, SOURCE, conversation_id=3)

    assert [(item.speaker, item.text) for item in segments] == [
        ("STAGE", unmatched),
        ("HAM", "The rest is silence."),
    ]
    assert [item.turn_id for item in segments] == [0, 1]
    assert all(item.conversation_id == 3 for item in segments)


def test_tokenized_corpus_has_exact_length_and_global_offsets():
    segments = parse_play_source(
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
        "ALGERNON. one two three four\n\n"
        "LANE. five six seven eight\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***",
        SOURCE,
        conversation_id=0,
    )
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")

    corpus = build_tokenized_corpus(segments, adapter, seq_len=8)

    assert corpus.tokens.shape == (8,)
    assert corpus.tokens.dtype == np.uint32
    assert corpus.token_index.shape == (8,)
    assert corpus.token_index[0]["position"] == 0
    assert corpus.token_index[-1]["position"] == 7
    for row in corpus.token_index:
        piece = corpus.text[int(row["char_start"]):int(row["char_end"])]
        assert piece
        assert int(row["token_id"]) == corpus.tokens[int(row["position"])]
    assert {int(row["segment_id"]) for row in corpus.token_index} == {0, 1}
    assert corpus.segments[0]["source_id"] == SOURCE.source_id
    assert corpus.segments[0]["speaker"] == "ALGERNON"
    assert corpus.segments[1]["turn_id"] == 1


def test_tokenized_corpus_global_slices_equal_adapter_token_pieces():
    class RecordingTokenizer:
        def __init__(self):
            self.pieces = []

        def encode_with_offsets(self, text):
            encoded = FakeFastTokenizer()(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            tokens = [
                EncodedToken(
                    token_id=token_id,
                    piece=text[start:end],
                    start=start,
                    end=end,
                )
                for token_id, (start, end) in zip(
                    encoded["input_ids"],
                    encoded["offset_mapping"],
                    strict=True,
                )
            ]
            self.pieces.extend(item.piece for item in tokens)
            return tokens

    tokenizer = RecordingTokenizer()
    segments = [
        SourceSegment(SOURCE, 0, 0, "ALICE", "one two"),
        SourceSegment(SOURCE, 0, 1, "BOB", "three"),
    ]

    corpus = build_tokenized_corpus(segments, tokenizer, seq_len=5)

    assert [
        corpus.text[int(row["char_start"]):int(row["char_end"])]
        for row in corpus.token_index
    ] == tokenizer.pieces


@pytest.mark.parametrize(
    ("token", "error"),
    [
        (EncodedToken(-1, "A", 0, 1), "uint32"),
        (EncodedToken(2**32, "A", 0, 1), "uint32"),
        (EncodedToken(1, "", 0, 0), "0 <= start < end"),
        (EncodedToken(1, "A", 0, 999), "0 <= start < end"),
        (EncodedToken(1, "wrong", 0, 1), "piece"),
    ],
)
def test_tokenized_corpus_revalidates_adapter_contract(token, error):
    class InvalidAdapter:
        def encode_with_offsets(self, text):
            return [token]

    segments = [SourceSegment(SOURCE, 0, 0, "A", "text")]

    with pytest.raises(ValueError, match=error):
        build_tokenized_corpus(segments, InvalidAdapter(), seq_len=1)


def test_tokenized_corpus_rejects_non_monotonic_adapter_offsets():
    class InvalidAdapter:
        def encode_with_offsets(self, text):
            return [
                EncodedToken(1, text[1:2], 1, 2),
                EncodedToken(2, text[0:1], 0, 1),
            ]

    segments = [SourceSegment(SOURCE, 0, 0, "A", "text")]

    with pytest.raises(ValueError, match="monotonic and non-overlapping"):
        build_tokenized_corpus(segments, InvalidAdapter(), seq_len=2)


def test_tokenized_corpus_rejects_insufficient_real_text():
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")
    segments = parse_play_source(
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\nALGERNON. short\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***",
        SOURCE,
        conversation_id=0,
    )

    with pytest.raises(ValueError, match="only produced"):
        build_tokenized_corpus(segments, adapter, seq_len=100)


def test_tokenized_corpus_does_not_repeat_segments_to_meet_length():
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")
    segments = parse_play_source(
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\nALGERNON. one two\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***",
        SOURCE,
        conversation_id=0,
    )

    with pytest.raises(ValueError, match=r"only produced 3 tokens; required 4"):
        build_tokenized_corpus(segments, adapter, seq_len=4)


def test_tokenized_corpus_preserves_order_while_covering_all_input_sources():
    sources = [
        PublicTextSource(
            source_id=f"source-{index}",
            ebook_id=index + 1,
            title=f"Source {index}",
            author="Human",
            url=f"https://example.invalid/{index}",
        )
        for index in range(4)
    ]
    segments = [
        SourceSegment(source, index, turn_id, "SPEAKER", f"{source.source_id} {turn_id} text")
        for index, source in enumerate(sources)
        for turn_id in range(2)
    ]
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")

    corpus = build_tokenized_corpus(segments, adapter, seq_len=20)

    segment_by_id = {segment["segment_id"]: segment for segment in corpus.segments}
    token_source_ids = [
        segment_by_id[int(row["segment_id"])]["source_id"]
        for row in corpus.token_index
    ]
    assert corpus.tokens.shape == (20,)
    assert sum(token_source_ids.count(source.source_id) for source in sources) == 20
    assert all(token_source_ids.count(source.source_id) > 0 for source in sources)

    ordered_source_ids = [segment["source_id"] for segment in corpus.segments]
    assert list(dict.fromkeys(ordered_source_ids)) == [source.source_id for source in sources]
    assert ordered_source_ids == sorted(
        ordered_source_ids,
        key=lambda source_id: [source.source_id for source in sources].index(source_id),
    )
    for source in sources:
        turns = [
            segment["turn_id"]
            for segment in corpus.segments
            if segment["source_id"] == source.source_id
        ]
        assert turns == sorted(turns)
    identities = [
        (segment["source_id"], segment["conversation_id"], segment["turn_id"])
        for segment in corpus.segments
    ]
    assert len(identities) == len(set(identities))


def test_tokenized_corpus_rejects_sequence_too_short_for_all_sources():
    sources = [
        PublicTextSource(
            source_id=f"source-{index}",
            ebook_id=index + 1,
            title=f"Source {index}",
            author="Human",
            url=f"https://example.invalid/{index}",
        )
        for index in range(4)
    ]
    segments = [
        SourceSegment(source, index, 0, "SPEAKER", source.source_id)
        for index, source in enumerate(sources)
    ]
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")

    with pytest.raises(ValueError, match="at least one token per source/conversation"):
        build_tokenized_corpus(segments, adapter, seq_len=3)
