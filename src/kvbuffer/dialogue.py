from __future__ import annotations

from dataclasses import asdict, dataclass
import random
import re
from typing import Any


@dataclass(frozen=True)
class DialogueSegment:
    conversation_id: int
    turn_id: int
    role: str
    text: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


TOPICS = [
    "KV cache offload",
    "NPU buffer replacement",
    "DDR load latency",
    "top-k attention retrieval",
    "long-context dialogue memory",
    "token id inspection",
]

ENTITIES = [
    "session_alpha",
    "router_config",
    "tool_call_17",
    "user_profile_cn",
    "memory_window",
    "decode_step",
]


def generate_dialogue_segments(segment_count: int, seed: int) -> list[DialogueSegment]:
    if segment_count <= 0:
        raise ValueError("segment_count must be positive")

    rng = random.Random(seed)
    segments: list[DialogueSegment] = [
        DialogueSegment(
            conversation_id=0,
            turn_id=0,
            role="system",
            text=(
                "You are an AI systems engineer optimizing KV cache movement "
                "between NPU memory and DDR. Track repeated entities, code spans, "
                "Chinese notes, latency measurements, and delayed references.\n"
                "```python\n"
                "kv_source = 'NPU' if cache_hit else 'DDR'\n"
                "```\n"
            ),
        )
    ]

    for turn_id in range(1, segment_count):
        role = "user" if turn_id % 2 else "assistant"
        topic = rng.choice(TOPICS)
        entity = rng.choice(ENTITIES)
        window = rng.choice([128, 512, 2048, 8192])
        latency = rng.choice([3.5, 7.25, 12.0, 25.0])

        if turn_id % 7 == 0:
            text = (
                f"Please revisit {entity} from earlier turns and compare {topic} "
                f"when the NPU buffer window is {window} tokens. 中文备注: 关注命中率、"
                f"延迟和DDR加载次数。"
            )
        elif turn_id % 5 == 0:
            text = (
                "```python\n"
                f"def score_{turn_id}(hit_rate, ddr_loads):\n"
                f"    penalty = ddr_loads * {latency}\n"
                "    return hit_rate - penalty / 100000.0\n"
                "```\n"
                f"The code block is tied to {entity} and {topic}."
            )
        elif role == "user":
            text = (
                f"For {topic}, explain how {entity} changes if top-k retrieval "
                f"touches old tokens outside a {window}-token recent window."
            )
        else:
            text = (
                f"The likely behavior for {entity} is bursty reuse: recent tokens "
                f"are hot, but summaries and tool results become active again. "
                f"Use token id checks before loading KV from DDR."
            )

        segments.append(
            DialogueSegment(
                conversation_id=0,
                turn_id=turn_id,
                role=role,
                text=text,
            )
        )

    return segments


def segments_from_source_text(
    text: str,
    source_name: str,
    source_kind: str = "auto",
) -> list[DialogueSegment]:
    body = _strip_gutenberg_boilerplate(text)
    kind = _detect_source_kind(body) if source_kind == "auto" else source_kind
    if kind == "play":
        segments = _segments_from_play_text(body)
    elif kind == "paragraphs":
        segments = _segments_from_paragraphs(body)
    else:
        raise ValueError("source_kind must be auto, play, or paragraphs")
    if not segments:
        raise ValueError(f"source text {source_name!r} did not produce any segments")
    return segments


def _strip_gutenberg_boilerplate(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    start = re.search(r"\*\*\* START OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", normalized)
    if start is not None:
        normalized = normalized[start.end() :]
    end = re.search(r"\*\*\* END OF (?:THE )?PROJECT GUTENBERG EBOOK.*", normalized)
    if end is not None:
        normalized = normalized[: end.start()]
    return normalized.strip()


def _detect_source_kind(text: str) -> str:
    speaker_matches = re.findall(r"\b[A-Z][A-Z][A-Z .'-]{1,30}\.\s+", text)
    return "play" if len(speaker_matches) >= 8 else "paragraphs"


def _segments_from_play_text(text: str) -> list[DialogueSegment]:
    speaker_pattern = re.compile(r"\b([A-Z][A-Z][A-Z .'-]{1,30})\.\s+")
    matches = [
        match
        for match in speaker_pattern.finditer(text)
        if not _is_stage_heading(match.group(1))
    ]
    segments: list[DialogueSegment] = []
    for turn_id, match in enumerate(matches):
        next_start = matches[turn_id + 1].start() if turn_id + 1 < len(matches) else len(text)
        role = _normalize_role(match.group(1))
        content = _clean_source_segment(text[match.end() : next_start])
        if not content:
            continue
        segments.append(
            DialogueSegment(
                conversation_id=0,
                turn_id=len(segments),
                role=role,
                text=content,
            )
        )
    return segments


def _segments_from_paragraphs(text: str) -> list[DialogueSegment]:
    paragraphs = re.split(r"\n\s*\n+", text)
    segments: list[DialogueSegment] = []
    for paragraph in paragraphs:
        content = _clean_source_segment(paragraph)
        if not content:
            continue
        segments.append(
            DialogueSegment(
                conversation_id=0,
                turn_id=len(segments),
                role="text",
                text=content,
            )
        )
    return segments


def _is_stage_heading(value: str) -> bool:
    heading = value.strip().replace(" ", "_")
    return heading.startswith(("ACT_", "SCENE", "FIRST_ACT", "SECOND_ACT", "THIRD_ACT"))


def _normalize_role(value: str) -> str:
    role = re.sub(r"[^A-Z0-9]+", "_", value.strip()).strip("_")
    return role[:16] or "text"


def _clean_source_segment(text: str) -> str:
    without_stage = re.sub(r"\[[^\]]*\]", " ", text)
    compact = re.sub(r"\s+", " ", without_stage)
    return compact.strip()
