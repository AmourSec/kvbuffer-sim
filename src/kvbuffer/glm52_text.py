from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import re
from typing import Any, Protocol

import numpy as np

from kvbuffer.tokenizer import EncodedToken


@dataclass(frozen=True)
class PublicTextSource:
    source_id: str
    ebook_id: int
    title: str
    author: str
    url: str
    license: str = "Project Gutenberg License; public domain in the USA"


@dataclass(frozen=True)
class SourceSegment:
    source: PublicTextSource
    conversation_id: int
    turn_id: int
    speaker: str
    text: str


V2_TOKEN_INDEX_DTYPE = np.dtype([
    ("position", np.int32),
    ("token_id", np.uint32),
    ("segment_id", np.int32),
    ("char_start", np.int64),
    ("char_end", np.int64),
])
_UINT32_MAX = int(np.iinfo(np.uint32).max)


@dataclass(frozen=True)
class TokenizedCorpus:
    text: str
    segments: list[dict[str, Any]]
    tokens: np.ndarray
    token_index: np.ndarray


GLM52_DIALOGUE_SOURCES = (
    PublicTextSource("gutenberg-844", 844, "The Importance of Being Earnest", "Oscar Wilde",
                     "https://www.gutenberg.org/files/844/844-0.txt"),
    PublicTextSource("gutenberg-3825", 3825, "Pygmalion", "George Bernard Shaw",
                     "https://www.gutenberg.org/ebooks/3825.txt.utf-8"),
    PublicTextSource("gutenberg-1524", 1524, "Hamlet", "William Shakespeare",
                     "https://www.gutenberg.org/ebooks/1524.txt.utf-8"),
    PublicTextSource("gutenberg-2542", 2542, "A Doll's House", "Henrik Ibsen",
                     "https://www.gutenberg.org/ebooks/2542.txt.utf-8"),
)


class OffsetTokenizer(Protocol):
    def encode_with_offsets(self, text: str) -> list[EncodedToken]: ...


_GUTENBERG_START = re.compile(
    r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$",
    re.IGNORECASE,
)
_GUTENBERG_END = re.compile(
    r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$",
    re.IGNORECASE,
)
_DOTTED_SPEAKER_TITLE = r"(?:MR|MRS|MS|DR|PROF|REV|CAPT|COL|GEN|LT|ST)\."
_UPPERCASE_SPEAKER_NAME = (
    r"[A-Z][A-Z0-9']*(?:[ \t-]+[A-Z0-9][A-Z0-9']*)*"
)
_UPPERCASE_SPEAKER_LABEL = (
    rf"(?:{_DOTTED_SPEAKER_TITLE}[ \t]+)?{_UPPERCASE_SPEAKER_NAME}"
)
_UPPERCASE_CUE = re.compile(
    rf"^(?P<speaker>{_UPPERCASE_SPEAKER_LABEL})[\.:]"
    r"[ \t]*(?P<text>.*)$"
)
_UPPERCASE_STAGE_CUE = re.compile(
    rf"^(?P<speaker>{_UPPERCASE_SPEAKER_LABEL})"
    r"(?P<text>[ \t]+\[.*)$"
)
_SHAKESPEARE_ABBREVIATION_CUE = re.compile(
    r"^(?P<speaker>"
    r"Ham|Hor|Pol|Laer|Oph|Cla|King|Queen|Ger|Ghost|Mar|Ber|Fran|Rey|Vol|"
    r"Ros|Guil|Osr|Fort|Priest|Player|Players|Gent|Lord|Sailor|Messenger"
    r")\.[ \t]*(?P<text>.*)$",
    re.IGNORECASE,
)
_NON_SPEAKER_HEADINGS = {"ACT", "SCENE", "PROLOGUE", "EPILOGUE"}


def _extract_gutenberg_body(text: str) -> str:
    lines = text.splitlines()
    try:
        start = next(index for index, line in enumerate(lines) if _GUTENBERG_START.match(line))
        end = next(
            index
            for index, line in enumerate(lines[start + 1:], start + 1)
            if _GUTENBERG_END.match(line)
        )
    except StopIteration as exc:
        raise ValueError("Project Gutenberg START/END markers are required") from exc
    return "\n".join(lines[start + 1:end])


def _parse_cue(line: str) -> tuple[str, str] | None:
    for pattern in (_UPPERCASE_STAGE_CUE, _UPPERCASE_CUE, _SHAKESPEARE_ABBREVIATION_CUE):
        match = pattern.match(line)
        if match is None:
            continue
        speaker = match.group("speaker").strip().upper()
        if speaker in _NON_SPEAKER_HEADINGS:
            return None
        return speaker, match.group("text")
    return None


def parse_play_source(
    text: str,
    source: PublicTextSource,
    conversation_id: int,
) -> list[SourceSegment]:
    """Extract marked Gutenberg body text into dialogue and STAGE segments."""
    body = _extract_gutenberg_body(text)
    parsed: list[tuple[str, str]] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return

        speaker: str | None = None
        segment_lines: list[str] = []

        def flush_segment() -> None:
            nonlocal speaker, segment_lines
            if speaker is not None:
                parsed.append((speaker, "\n".join(segment_lines)))
            speaker = None
            segment_lines = []

        for line in paragraph:
            cue = _parse_cue(line)
            if cue is not None:
                flush_segment()
                speaker, cue_text = cue
                if cue_text:
                    segment_lines.append(cue_text)
            else:
                if speaker is None:
                    speaker = "STAGE"
                segment_lines.append(line)
        flush_segment()
        paragraph = []

    for line in body.split("\n"):
        if not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line)
    flush_paragraph()

    return [
        SourceSegment(
            source=source,
            conversation_id=conversation_id,
            turn_id=turn_id,
            speaker=speaker,
            text=segment_text,
        )
        for turn_id, (speaker, segment_text) in enumerate(parsed)
    ]


def _segment_metadata(
    segment: SourceSegment,
    segment_id: int,
    char_start: int,
    char_end: int,
) -> dict[str, Any]:
    return {
        "segment_id": segment_id,
        "source_id": segment.source.source_id,
        "ebook_id": segment.source.ebook_id,
        "title": segment.source.title,
        "author": segment.source.author,
        "url": segment.source.url,
        "license": segment.source.license,
        "conversation_id": segment.conversation_id,
        "turn_id": segment.turn_id,
        "speaker": segment.speaker,
        "char_start": char_start,
        "char_end": char_end,
    }


def _validate_adapter_tokens(
    encoded: Any,
    text: str,
) -> list[EncodedToken]:
    if not isinstance(encoded, list):
        raise ValueError("tokenizer must return a list of EncodedToken values")

    validated: list[EncodedToken] = []
    previous_end = 0
    for index, item in enumerate(encoded):
        if not isinstance(item, EncodedToken):
            raise ValueError(f"tokenizer token {index} must be an EncodedToken")
        if isinstance(item.token_id, bool) or not isinstance(item.token_id, Integral):
            raise ValueError(f"tokenizer token {index} id must be an integer")
        token_id = int(item.token_id)
        if not 0 <= token_id <= _UINT32_MAX:
            raise ValueError(f"tokenizer token {index} id must fit uint32")
        if (
            isinstance(item.start, bool)
            or not isinstance(item.start, Integral)
            or isinstance(item.end, bool)
            or not isinstance(item.end, Integral)
        ):
            raise ValueError(f"tokenizer token {index} offsets must be integers")
        start = int(item.start)
        end = int(item.end)
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"tokenizer token {index} must satisfy "
                f"0 <= start < end <= {len(text)}"
            )
        if start < previous_end:
            raise ValueError("tokenizer offsets must be monotonic and non-overlapping")
        piece = text[start:end]
        if item.piece != piece:
            raise ValueError(
                f"tokenizer token {index} piece must equal text[start:end]"
            )
        validated.append(EncodedToken(token_id, piece, start, end))
        previous_end = end
    return validated


def build_tokenized_corpus(
    segments: list[SourceSegment],
    tokenizer: OffsetTokenizer,
    seq_len: int,
) -> TokenizedCorpus:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    grouped_segments: list[list[tuple[SourceSegment, str, list[EncodedToken]]]] = []
    group_keys: list[tuple[str, int]] = []
    seen_group_keys: set[tuple[str, int]] = set()
    current_key: tuple[str, int] | None = None
    for segment in segments:
        key = (segment.source.source_id, segment.conversation_id)
        if key != current_key:
            if key in seen_group_keys:
                raise ValueError(
                    "source/conversation segments must be contiguous and ordered"
                )
            grouped_segments.append([])
            group_keys.append(key)
            seen_group_keys.add(key)
            current_key = key
        chunk = f"{segment.speaker}: {segment.text}\n"
        grouped_segments[-1].append(
            (
                segment,
                chunk,
                _validate_adapter_tokens(tokenizer.encode_with_offsets(chunk), chunk),
            )
        )

    if seq_len < len(grouped_segments):
        raise ValueError(
            "seq_len is too short to allocate at least one token per "
            f"source/conversation: seq_len={seq_len}, groups={len(grouped_segments)}"
        )

    group_capacities = [
        sum(len(encoded) for _, _, encoded in group)
        for group in grouped_segments
    ]
    for key, capacity in zip(group_keys, group_capacities, strict=True):
        if capacity == 0:
            raise ValueError(
                "source/conversation produced no tokens: "
                f"source_id={key[0]!r}, conversation_id={key[1]}"
            )
    total_capacity = sum(group_capacities)
    if total_capacity < seq_len:
        raise ValueError(
            f"real dialogue only produced {total_capacity} tokens; required {seq_len}"
        )

    text_parts: list[str] = []
    metadata: list[dict[str, Any]] = []
    token_ids: list[int] = []
    token_rows: list[tuple[int, int, int, int, int]] = []
    char_cursor = 0

    remaining_capacity = total_capacity
    for group_index, group in enumerate(grouped_segments):
        remaining_tokens = seq_len - len(token_ids)
        groups_remaining = len(grouped_segments) - group_index
        later_capacity = remaining_capacity - group_capacities[group_index]
        minimum = max(1, remaining_tokens - later_capacity)
        maximum = min(
            group_capacities[group_index],
            remaining_tokens - (groups_remaining - 1),
        )
        target = (remaining_tokens + groups_remaining - 1) // groups_remaining
        group_budget = min(max(target, minimum), maximum)
        remaining_capacity = later_capacity

        for segment, chunk, encoded in group:
            if group_budget == 0:
                break
            included = encoded[:group_budget]
            if not included:
                continue
            if len(included) < len(encoded):
                chunk = chunk[:included[-1].end]

            segment_id = len(metadata)
            chunk_start = char_cursor
            text_parts.append(chunk)
            char_cursor += len(chunk)
            metadata.append(
                _segment_metadata(segment, segment_id, chunk_start, char_cursor)
            )
            for item in included:
                position = len(token_ids)
                token_ids.append(item.token_id)
                token_rows.append(
                    (
                        position,
                        item.token_id,
                        segment_id,
                        chunk_start + item.start,
                        chunk_start + item.end,
                    )
                )
            group_budget -= len(included)

        if group_budget != 0:
            raise AssertionError("source/conversation token budget exceeded capacity")

    token_index = np.array(token_rows, dtype=V2_TOKEN_INDEX_DTYPE)
    return TokenizedCorpus(
        text="".join(text_parts),
        segments=metadata,
        tokens=np.array(token_ids, dtype=np.uint32),
        token_index=token_index,
    )
