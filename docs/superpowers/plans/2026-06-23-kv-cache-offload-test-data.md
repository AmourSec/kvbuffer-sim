# KV Cache Offload Test Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python 3.12 + NumPy framework that generates 128K-token KV-cache experiment datasets, reads mmap mock KV data, inspects tokens, simulates NPU buffer replacement policies, and reports metrics.

**Architecture:** The package uses a `src/kvbuffer` layout with focused modules for configuration, tokenization, dialogue synthesis, KV memmap generation, access-trace generation, dataset reading, replacement policies, simulation, and metrics. Dataset generation is deterministic from manifest settings and produces portable files that can be copied to a Linux/NPU server without macOS-specific dependencies.

**Tech Stack:** Python 3.12, NumPy, pytest, standard-library argparse/json/pathlib/dataclasses.

---

## File Structure

- Create `pyproject.toml`: package metadata, Python 3.12 requirement, NumPy runtime dependency, pytest dev dependency.
- Create `README.md`: venv setup, quick dataset generation, simulation, and Linux migration notes.
- Create `.gitignore`: ignore `.venv`, generated datasets, caches, and Python build output.
- Create `src/kvbuffer/__init__.py`: package version export.
- Create `src/kvbuffer/config.py`: model profile, dataset preset, simulator cost dataclasses.
- Create `src/kvbuffer/tokenizer.py`: deterministic local tokenizer with stable token ids and offsets.
- Create `src/kvbuffer/dialogue.py`: reproducible dialogue segment generator.
- Create `src/kvbuffer/kv.py`: deterministic mmap KV writer and opener.
- Create `src/kvbuffer/trace.py`: top-k access trace generator.
- Create `src/kvbuffer/dataset.py`: dataset writer, manifest handling, reader API.
- Create `src/kvbuffer/policies.py`: LRU, LFU, FIFO, random, and oracle replacement policies.
- Create `src/kvbuffer/metrics.py`: metric aggregation helpers.
- Create `src/kvbuffer/simulator.py`: fixed-size NPU buffer simulation loop.
- Create `scripts/generate_dataset.py`: CLI for tiny and full dataset generation.
- Create `scripts/inspect_token.py`: CLI for token and KV inspection.
- Create `scripts/run_simulation.py`: CLI for replacement policy experiments.
- Create tests under `tests/` matching the production modules.

## Environment And Commit Notes

Use a project-local Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

The current workspace is not a git repository. When executing this plan in this workspace, skip commit commands and record the completed task in the chat. If executing in a git-enabled copy later, run the commit command shown in each task.

## Task 1: Project Skeleton And Python 3.12 Package Metadata

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `.gitignore`
- Create: `src/kvbuffer/__init__.py`
- Test: `tests/test_project_metadata.py`

- [ ] **Step 1: Write the failing package metadata test**

Create `tests/test_project_metadata.py`:

```python
import sys

import kvbuffer


def test_package_imports_on_python_312_or_newer():
    assert sys.version_info >= (3, 12)
    assert kvbuffer.__version__ == "0.1.0"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_project_metadata.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer'`.

- [ ] **Step 3: Create package metadata and package init**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "kvbuffer"
version = "0.1.0"
description = "KV cache offload test-data generator and NPU buffer simulator"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
  "numpy>=1.26",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Create `src/kvbuffer/__init__.py`:

```python
"""KV cache offload dataset and simulation tools."""

__version__ = "0.1.0"
```

Create `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
build/
dist/
*.egg-info/
datasets/
```

Create `README.md`:

```markdown
# kvbuffer

Python 3.12 + NumPy tools for generating KV-cache offload test data and simulating fixed-size NPU buffer replacement policies.

## Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

## Quick Start

```bash
python scripts/generate_dataset.py --preset tiny --output datasets/tiny
python scripts/inspect_token.py --dataset datasets/tiny --position 12
python scripts/run_simulation.py --dataset datasets/tiny --policy lru --buffer-size 512
```

The generated dataset is portable across macOS and Linux because it uses JSON, NumPy `.npy` / `.npz`, and NumPy memmap files. No NPU runtime is required for generation or simulation.
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest tests/test_project_metadata.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

Run only in a git repository:

```bash
git add pyproject.toml README.md .gitignore src/kvbuffer/__init__.py tests/test_project_metadata.py
git commit -m "chore: add python package skeleton"
```

## Task 2: Configuration Dataclasses And Presets

**Files:**
- Create: `src/kvbuffer/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py`:

```python
import pytest

from kvbuffer.config import (
    DatasetPreset,
    ModelProfile,
    SimulatorCosts,
    deepseek_v3_mla_profile,
    get_preset,
)


def test_deepseek_profile_uses_public_v3_like_defaults():
    profile = deepseek_v3_mla_profile()

    assert profile.name == "deepseek-v3-mla"
    assert profile.vocab_size == 129_280
    assert profile.n_layers == 61
    assert profile.n_heads == 128
    assert profile.kv_lora_rank == 512
    assert profile.qk_rope_head_dim == 64
    assert profile.v_head_dim == 128
    assert profile.kv_width == 576


def test_dataset_presets_include_tiny_and_full():
    tiny = get_preset("tiny")
    full = get_preset("full")

    assert isinstance(tiny, DatasetPreset)
    assert tiny.seq_len == 4096
    assert tiny.topk == 128
    assert tiny.decode_steps == 64
    assert tiny.buffer_size == 512
    assert full.seq_len == 131_072
    assert full.topk == 2048
    assert full.decode_steps == 512
    assert full.buffer_size == 8192


def test_get_preset_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("large-but-not-defined")


def test_simulator_cost_defaults_are_positive():
    costs = SimulatorCosts()

    assert costs.hit_cost > 0
    assert costs.ddr_load_cost > costs.hit_cost
    assert costs.eviction_cost >= 0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.config'`.

- [ ] **Step 3: Implement config module**

Create `src/kvbuffer/config.py`:

```python
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    name: str
    vocab_size: int
    n_layers: int
    n_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    v_head_dim: int
    dtype: str = "float16"

    @property
    def kv_width(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kv_width"] = self.kv_width
        return data


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    seq_len: int
    topk: int
    decode_steps: int
    buffer_size: int
    seed: int = 20260623

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulatorCosts:
    hit_cost: float = 1.0
    ddr_load_cost: float = 25.0
    eviction_cost: float = 2.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def deepseek_v3_mla_profile() -> ModelProfile:
    return ModelProfile(
        name="deepseek-v3-mla",
        vocab_size=129_280,
        n_layers=61,
        n_heads=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=128,
        dtype="float16",
    )


PRESETS: dict[str, DatasetPreset] = {
    "tiny": DatasetPreset(
        name="tiny",
        seq_len=4096,
        topk=128,
        decode_steps=64,
        buffer_size=512,
    ),
    "full": DatasetPreset(
        name="full",
        seq_len=131_072,
        topk=2048,
        decode_steps=512,
        buffer_size=8192,
    ),
}


def get_preset(name: str) -> DatasetPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        names = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown preset {name!r}; available presets: {names}") from exc
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_config.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/config.py tests/test_config.py
git commit -m "feat: add dataset and model configuration"
```

## Task 3: Deterministic Local Tokenizer

**Files:**
- Create: `src/kvbuffer/tokenizer.py`
- Test: `tests/test_tokenizer.py`

- [ ] **Step 1: Write failing tokenizer tests**

Create `tests/test_tokenizer.py`:

```python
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
    offsets = [(item.start, item.end) for item in encoded]

    assert "abc" in pieces
    assert "中" in pieces
    assert "文" in pieces
    assert "123" in pieces
    assert offsets[0] == (0, 3)


def test_decode_debug_joins_token_pieces():
    tokenizer = LocalTokenizer(vocab_size=1024)
    encoded = tokenizer.encode_with_offsets("alpha beta")

    assert tokenizer.decode_debug(encoded) == "alpha beta"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_tokenizer.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.tokenizer'`.

- [ ] **Step 3: Implement tokenizer**

Create `src/kvbuffer/tokenizer.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re


TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*"
    r"|\d+\.\d+"
    r"|\d+"
    r"|[\u4e00-\u9fff]"
    r"|\s+"
    r"|[^\s]",
    re.UNICODE,
)


@dataclass(frozen=True)
class EncodedToken:
    token_id: int
    piece: str
    start: int
    end: int


class LocalTokenizer:
    def __init__(self, vocab_size: int, seed: int = 20260623) -> None:
        if vocab_size <= 16:
            raise ValueError("vocab_size must be greater than 16")
        self.vocab_size = vocab_size
        self.seed = seed

    def encode(self, text: str) -> list[int]:
        return [item.token_id for item in self.encode_with_offsets(text)]

    def encode_with_offsets(self, text: str) -> list[EncodedToken]:
        tokens: list[EncodedToken] = []
        for match in TOKEN_PATTERN.finditer(text):
            piece = match.group(0)
            token_id = self.token_id(piece)
            tokens.append(
                EncodedToken(
                    token_id=token_id,
                    piece=piece,
                    start=match.start(),
                    end=match.end(),
                )
            )
        return tokens

    def token_id(self, piece: str) -> int:
        payload = f"{self.seed}:{piece}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        value = int.from_bytes(digest, byteorder="little", signed=False)
        return value % self.vocab_size

    def decode_debug(self, tokens: list[EncodedToken]) -> str:
        return "".join(item.piece for item in tokens)
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_tokenizer.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/tokenizer.py tests/test_tokenizer.py
git commit -m "feat: add deterministic local tokenizer"
```

## Task 4: Synthetic Dialogue Segment Generator

**Files:**
- Create: `src/kvbuffer/dialogue.py`
- Test: `tests/test_dialogue.py`

- [ ] **Step 1: Write failing dialogue tests**

Create `tests/test_dialogue.py`:

```python
from kvbuffer.dialogue import generate_dialogue_segments


def test_dialogue_generator_is_reproducible():
    first = generate_dialogue_segments(segment_count=12, seed=7)
    second = generate_dialogue_segments(segment_count=12, seed=7)

    assert first == second
    assert len(first) == 12


def test_dialogue_contains_roles_code_and_chinese_text():
    segments = generate_dialogue_segments(segment_count=24, seed=3)
    roles = {segment.role for segment in segments}
    joined = "\n".join(segment.text for segment in segments)

    assert {"system", "user", "assistant"}.issubset(roles)
    assert "```python" in joined
    assert "KV cache" in joined
    assert "中文" in joined or "延迟" in joined
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_dialogue.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.dialogue'`.

- [ ] **Step 3: Implement dialogue generator**

Create `src/kvbuffer/dialogue.py`:

```python
from __future__ import annotations

from dataclasses import asdict, dataclass
import random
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
                "Chinese notes, latency measurements, and delayed references."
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_dialogue.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/dialogue.py tests/test_dialogue.py
git commit -m "feat: add synthetic dialogue generator"
```

## Task 5: Deterministic KV Memmap Writer

**Files:**
- Create: `src/kvbuffer/kv.py`
- Test: `tests/test_kv.py`

- [ ] **Step 1: Write failing KV memmap tests**

Create `tests/test_kv.py`:

```python
import numpy as np

from kvbuffer.config import deepseek_v3_mla_profile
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_kv.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.kv'`.

- [ ] **Step 3: Implement KV memmap module**

Create `src/kvbuffer/kv.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np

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


def open_kv_memmap(path: str | Path, seq_len: int, kv_width: int) -> np.memmap:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if kv_width <= 0:
        raise ValueError("kv_width must be positive")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return np.memmap(path, dtype=np.float16, mode="r", shape=(seq_len, kv_width))
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_kv.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/kv.py tests/test_kv.py
git commit -m "feat: add deterministic kv memmap writer"
```

## Task 6: Top-K Access Trace Generator

**Files:**
- Create: `src/kvbuffer/trace.py`
- Test: `tests/test_trace.py`

- [ ] **Step 1: Write failing trace tests**

Create `tests/test_trace.py`:

```python
import numpy as np

from kvbuffer.trace import generate_access_trace


def test_trace_shapes_and_ranges_are_valid():
    trace = generate_access_trace(seq_len=4096, topk=128, decode_steps=16, seed=5)

    assert trace.positions.shape == (16, 128)
    assert trace.weights.shape == (16, 128)
    assert trace.query_positions.shape == (16,)
    assert trace.positions.dtype == np.int32
    assert trace.weights.dtype == np.float32
    assert int(trace.positions.min()) >= 0
    assert int(trace.positions.max()) < 4096


def test_trace_is_deterministic_for_same_seed():
    first = generate_access_trace(seq_len=1024, topk=64, decode_steps=8, seed=99)
    second = generate_access_trace(seq_len=1024, topk=64, decode_steps=8, seed=99)

    np.testing.assert_array_equal(first.positions, second.positions)
    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_array_equal(first.query_positions, second.query_positions)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_trace.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.trace'`.

- [ ] **Step 3: Implement access trace generator**

Create `src/kvbuffer/trace.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AccessTrace:
    positions: np.ndarray
    weights: np.ndarray
    query_positions: np.ndarray


def generate_access_trace(
    seq_len: int,
    topk: int,
    decode_steps: int,
    seed: int,
) -> AccessTrace:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if topk <= 0:
        raise ValueError("topk must be positive")
    if topk > seq_len:
        raise ValueError("topk must be less than or equal to seq_len")
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")

    rng = np.random.default_rng(seed)
    query_positions = np.linspace(seq_len // 2, seq_len - 1, decode_steps, dtype=np.int32)
    positions = np.empty((decode_steps, topk), dtype=np.int32)
    weights = np.empty((decode_steps, topk), dtype=np.float32)
    anchors = np.array(
        sorted({0, 1, 2, 32, 128, seq_len // 4, seq_len // 2, max(0, seq_len - 1024)}),
        dtype=np.int32,
    )

    for step, query in enumerate(query_positions):
        recent_count = max(1, topk // 2)
        anchor_count = max(1, topk // 5)
        burst_count = max(1, topk // 5)
        random_count = topk - recent_count - anchor_count - burst_count

        recent_start = max(0, int(query) - max(recent_count * 4, 64))
        recent_pool = np.arange(recent_start, int(query) + 1, dtype=np.int32)
        recent = rng.choice(recent_pool, size=min(recent_count, recent_pool.size), replace=False)

        anchor_choices = []
        for anchor in anchors:
            low = max(0, int(anchor) - 16)
            high = min(seq_len, int(anchor) + 17)
            anchor_choices.extend(range(low, high))
        anchor_pool = np.array(sorted(set(anchor_choices)), dtype=np.int32)
        anchor_hits = rng.choice(anchor_pool, size=min(anchor_count, anchor_pool.size), replace=False)

        burst_center = int((step * 997 + seed * 17) % seq_len)
        burst_low = max(0, burst_center - 64)
        burst_high = min(seq_len, burst_center + 65)
        burst_pool = np.arange(burst_low, burst_high, dtype=np.int32)
        burst = rng.choice(burst_pool, size=min(burst_count, burst_pool.size), replace=False)

        random_hits = rng.choice(seq_len, size=max(0, random_count), replace=False).astype(np.int32)
        combined = np.unique(np.concatenate([recent, anchor_hits, burst, random_hits]))
        while combined.size < topk:
            extra = rng.choice(seq_len, size=topk - combined.size, replace=False).astype(np.int32)
            combined = np.unique(np.concatenate([combined, extra]))
        selected = combined[:topk].astype(np.int32)
        rng.shuffle(selected)
        positions[step] = selected
        rank_weights = np.linspace(1.0, 0.01, topk, dtype=np.float32)
        weights[step] = rank_weights

    return AccessTrace(positions=positions, weights=weights, query_positions=query_positions)
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_trace.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/trace.py tests/test_trace.py
git commit -m "feat: add top-k access trace generator"
```

## Task 7: Dataset Writer And Reader

**Files:**
- Create: `src/kvbuffer/dataset.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: Write failing dataset tests**

Create `tests/test_dataset.py`:

```python
import json

import numpy as np
import pytest

from kvbuffer.config import deepseek_v3_mla_profile, get_preset
from kvbuffer.dataset import DatasetReader, generate_dataset


def test_generate_dataset_creates_manifest_declared_files(tmp_path):
    output = tmp_path / "tiny"
    preset = get_preset("tiny")
    profile = deepseek_v3_mla_profile()

    generate_dataset(output, preset=preset, profile=profile)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for relative_path in manifest["files"].values():
        assert (output / relative_path).exists()

    tokens = np.load(output / "tokens.npy")
    token_index = np.load(output / "token_index.npy", allow_pickle=False)

    assert tokens.shape == (preset.seq_len,)
    assert token_index.shape == (preset.seq_len,)
    assert manifest["preset"]["topk"] == preset.topk
    assert manifest["model"]["kv_width"] == profile.kv_width


def test_dataset_reader_returns_token_metadata_kv_and_requests(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    reader = DatasetReader(output)

    assert isinstance(reader.token_id(0), int)
    record = reader.token_record(0)
    assert record["position"] == 0
    assert record["role"] in {"system", "user", "assistant"}
    assert reader.kv(0).shape == (reader.model_profile.kv_width,)
    assert reader.request_positions(0).shape == (reader.preset.topk,)


def test_dataset_reader_rejects_out_of_range_position(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    reader = DatasetReader(output)

    with pytest.raises(IndexError, match="position out of range"):
        reader.token_id(reader.preset.seq_len)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_dataset.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.dataset'`.

- [ ] **Step 3: Implement dataset module**

Create `src/kvbuffer/dataset.py`:

```python
from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
from typing import Any

import numpy as np

from kvbuffer.config import DatasetPreset, ModelProfile, deepseek_v3_mla_profile
from kvbuffer.dialogue import DialogueSegment, generate_dialogue_segments
from kvbuffer.kv import create_kv_memmap, open_kv_memmap
from kvbuffer.tokenizer import LocalTokenizer
from kvbuffer.trace import generate_access_trace


TOKEN_INDEX_DTYPE = np.dtype(
    [
        ("position", np.int32),
        ("token_id", np.uint32),
        ("segment_id", np.int32),
        ("conversation_id", np.int32),
        ("turn_id", np.int32),
        ("role", "U16"),
        ("char_start", np.int32),
        ("char_end", np.int32),
    ]
)


def _dataclass_from_dict(cls: type[Any], data: dict[str, Any]) -> Any:
    names = {field.name for field in fields(cls)}
    return cls(**{name: data[name] for name in names})


def _write_text_jsonl(path: Path, segments: list[DialogueSegment]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for segment in segments:
            handle.write(json.dumps(segment.to_json(), ensure_ascii=False) + "\n")


def _build_tokens_and_index(
    segments: list[DialogueSegment],
    tokenizer: LocalTokenizer,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    tokens: list[int] = []
    rows: list[tuple[int, int, int, int, int, str, int, int]] = []
    segment_id = 0

    while len(tokens) < seq_len:
        segment = segments[segment_id % len(segments)]
        encoded = tokenizer.encode_with_offsets(segment.text + "\n")
        for item in encoded:
            position = len(tokens)
            if position >= seq_len:
                break
            tokens.append(item.token_id)
            rows.append(
                (
                    position,
                    item.token_id,
                    segment_id % len(segments),
                    segment.conversation_id,
                    segment.turn_id,
                    segment.role,
                    item.start,
                    item.end,
                )
            )
        segment_id += 1

    token_array = np.asarray(tokens, dtype=np.uint32)
    token_index = np.asarray(rows, dtype=TOKEN_INDEX_DTYPE)
    return token_array, token_index


def generate_dataset(
    output_dir: str | Path,
    preset: DatasetPreset,
    profile: ModelProfile | None = None,
) -> dict[str, Any]:
    profile = profile or deepseek_v3_mla_profile()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(vocab_size=profile.vocab_size, seed=preset.seed)
    segments = generate_dialogue_segments(segment_count=96, seed=preset.seed)
    tokens, token_index = _build_tokens_and_index(segments, tokenizer, preset.seq_len)
    trace = generate_access_trace(
        seq_len=preset.seq_len,
        topk=preset.topk,
        decode_steps=preset.decode_steps,
        seed=preset.seed,
    )

    text_path = output / "text.jsonl"
    tokens_path = output / "tokens.npy"
    token_index_path = output / "token_index.npy"
    kv_path = output / "kv_cache.dat"
    requests_path = output / "requests.npz"
    manifest_path = output / "manifest.json"

    _write_text_jsonl(text_path, segments)
    np.save(tokens_path, tokens)
    np.save(token_index_path, token_index, allow_pickle=False)
    create_kv_memmap(kv_path, tokens=tokens, profile=profile, seed=preset.seed)
    np.savez_compressed(
        requests_path,
        positions=trace.positions,
        weights=trace.weights,
        query_positions=trace.query_positions,
    )

    manifest = {
        "preset": preset.to_dict(),
        "model": profile.to_dict(),
        "files": {
            "text": "text.jsonl",
            "tokens": "tokens.npy",
            "token_index": "token_index.npy",
            "kv_cache": "kv_cache.dat",
            "requests": "requests.npz",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


class DatasetReader:
    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.preset: DatasetPreset = _dataclass_from_dict(DatasetPreset, self.manifest["preset"])
        model_data = dict(self.manifest["model"])
        model_data.pop("kv_width", None)
        self.model_profile: ModelProfile = _dataclass_from_dict(ModelProfile, model_data)

        files = self.manifest["files"]
        self.tokens = np.load(self.dataset_dir / files["tokens"])
        self.token_index = np.load(self.dataset_dir / files["token_index"], allow_pickle=False)
        self.requests = np.load(self.dataset_dir / files["requests"])
        self.kv_cache = open_kv_memmap(
            self.dataset_dir / files["kv_cache"],
            seq_len=self.preset.seq_len,
            kv_width=self.model_profile.kv_width,
        )

    def _check_position(self, position: int) -> None:
        if position < 0 or position >= self.preset.seq_len:
            raise IndexError(f"position out of range: {position}")

    def token_id(self, position: int) -> int:
        self._check_position(position)
        return int(self.tokens[position])

    def token_record(self, position: int) -> dict[str, Any]:
        self._check_position(position)
        row = self.token_index[position]
        return {
            "position": int(row["position"]),
            "token_id": int(row["token_id"]),
            "segment_id": int(row["segment_id"]),
            "conversation_id": int(row["conversation_id"]),
            "turn_id": int(row["turn_id"]),
            "role": str(row["role"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
        }

    def kv(self, position: int) -> np.ndarray:
        self._check_position(position)
        return np.asarray(self.kv_cache[position])

    def request_positions(self, step: int) -> np.ndarray:
        positions = self.requests["positions"]
        if step < 0 or step >= positions.shape[0]:
            raise IndexError(f"step out of range: {step}")
        return positions[step]
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_dataset.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/dataset.py tests/test_dataset.py
git commit -m "feat: add dataset writer and reader"
```

## Task 8: Replacement Policies

**Files:**
- Create: `src/kvbuffer/policies.py`
- Test: `tests/test_policies.py`

- [ ] **Step 1: Write failing policy tests**

Create `tests/test_policies.py`:

```python
from kvbuffer.policies import (
    FifoPolicy,
    LfuPolicy,
    LruPolicy,
    OracleNextUsePolicy,
    RandomPolicy,
    create_policy,
)


def test_lru_evicts_least_recently_used_position():
    policy = LruPolicy()
    buffer = {1, 2, 3}
    policy.on_load(1, step=0)
    policy.on_load(2, step=1)
    policy.on_load(3, step=2)
    policy.on_access(2, step=3, hit=True)

    assert policy.evict(buffer, step=4) == 1


def test_lfu_evicts_lowest_frequency_with_lru_tie_break():
    policy = LfuPolicy()
    buffer = {1, 2, 3}
    for position in buffer:
        policy.on_load(position, step=position)
    policy.on_access(1, step=4, hit=True)
    policy.on_access(1, step=5, hit=True)
    policy.on_access(2, step=6, hit=True)

    assert policy.evict(buffer, step=7) == 3


def test_fifo_evicts_oldest_loaded_position():
    policy = FifoPolicy()
    buffer = {10, 20}
    policy.on_load(10, step=5)
    policy.on_load(20, step=6)

    assert policy.evict(buffer, step=7) == 10


def test_random_policy_is_seeded():
    first = RandomPolicy(seed=11)
    second = RandomPolicy(seed=11)
    buffer = {1, 2, 3, 4}

    assert first.evict(buffer, step=0) == second.evict(buffer, step=0)


def test_oracle_evicts_position_used_farthest_in_future():
    trace = [[1, 2], [1], [3], [2]]
    policy = OracleNextUsePolicy(trace_positions=trace)
    buffer = {1, 2, 3}

    assert policy.evict(buffer, step=0) == 3


def test_policy_factory_rejects_unknown_policy():
    try:
        create_policy("missing", seed=1, trace_positions=[])
    except ValueError as exc:
        assert "unknown policy" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_policies.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.policies'`.

- [ ] **Step 3: Implement policy module**

Create `src/kvbuffer/policies.py`:

```python
from __future__ import annotations

from bisect import bisect_right
import random
from typing import Iterable, Protocol


class ReplacementPolicy(Protocol):
    def on_load(self, position: int, step: int) -> None:
        pass

    def on_access(self, position: int, step: int, hit: bool) -> None:
        pass

    def evict(self, buffer: set[int], step: int) -> int:
        pass


class LruPolicy:
    def __init__(self) -> None:
        self.last_seen: dict[int, int] = {}

    def on_load(self, position: int, step: int) -> None:
        self.last_seen[position] = step

    def on_access(self, position: int, step: int, hit: bool) -> None:
        self.last_seen[position] = step

    def evict(self, buffer: set[int], step: int) -> int:
        return min(buffer, key=lambda position: self.last_seen.get(position, -1))


class LfuPolicy:
    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.last_seen: dict[int, int] = {}

    def on_load(self, position: int, step: int) -> None:
        self.counts[position] = self.counts.get(position, 0) + 1
        self.last_seen[position] = step

    def on_access(self, position: int, step: int, hit: bool) -> None:
        self.counts[position] = self.counts.get(position, 0) + 1
        self.last_seen[position] = step

    def evict(self, buffer: set[int], step: int) -> int:
        return min(buffer, key=lambda position: (self.counts.get(position, 0), self.last_seen.get(position, -1)))


class FifoPolicy:
    def __init__(self) -> None:
        self.loaded_at: dict[int, int] = {}

    def on_load(self, position: int, step: int) -> None:
        self.loaded_at[position] = step

    def on_access(self, position: int, step: int, hit: bool) -> None:
        return None

    def evict(self, buffer: set[int], step: int) -> int:
        return min(buffer, key=lambda position: self.loaded_at.get(position, -1))


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def on_load(self, position: int, step: int) -> None:
        return None

    def on_access(self, position: int, step: int, hit: bool) -> None:
        return None

    def evict(self, buffer: set[int], step: int) -> int:
        return self.rng.choice(sorted(buffer))


class OracleNextUsePolicy:
    def __init__(self, trace_positions: Iterable[Iterable[int]]) -> None:
        self.future_steps: dict[int, list[int]] = {}
        for step, row in enumerate(trace_positions):
            for position in row:
                self.future_steps.setdefault(int(position), []).append(step)

    def on_load(self, position: int, step: int) -> None:
        return None

    def on_access(self, position: int, step: int, hit: bool) -> None:
        return None

    def _next_use(self, position: int, step: int) -> int:
        steps = self.future_steps.get(position, [])
        index = bisect_right(steps, step)
        if index >= len(steps):
            return 10**18
        return steps[index]

    def evict(self, buffer: set[int], step: int) -> int:
        return max(buffer, key=lambda position: self._next_use(position, step))


def create_policy(
    name: str,
    seed: int,
    trace_positions: Iterable[Iterable[int]],
) -> ReplacementPolicy:
    if name == "lru":
        return LruPolicy()
    if name == "lfu":
        return LfuPolicy()
    if name == "fifo":
        return FifoPolicy()
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "oracle_next_use":
        return OracleNextUsePolicy(trace_positions=trace_positions)
    raise ValueError(f"unknown policy {name!r}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_policies.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/policies.py tests/test_policies.py
git commit -m "feat: add replacement policies"
```

## Task 9: Metrics And Simulator

**Files:**
- Create: `src/kvbuffer/metrics.py`
- Create: `src/kvbuffer/simulator.py`
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write failing simulator tests**

Create `tests/test_simulator.py`:

```python
import numpy as np

from kvbuffer.config import SimulatorCosts
from kvbuffer.simulator import simulate_trace


def test_simulator_counts_hits_misses_evictions_and_bytes():
    positions = np.array(
        [
            [1, 2],
            [2, 3],
            [1, 3],
        ],
        dtype=np.int32,
    )

    metrics = simulate_trace(
        positions=positions,
        buffer_size=2,
        policy_name="lru",
        kv_bytes_per_token=16,
        seed=1,
        costs=SimulatorCosts(hit_cost=1.0, ddr_load_cost=10.0, eviction_cost=2.0),
    )

    assert metrics["total_requests"] == 6
    assert metrics["hits"] == 3
    assert metrics["misses"] == 3
    assert metrics["evictions"] == 1
    assert metrics["estimated_ddr_bytes"] == 48
    assert metrics["hit_rate"] == 0.5
    assert metrics["misses_per_step_p50"] >= 0


def test_oracle_policy_runs_on_trace():
    positions = np.array([[1, 2], [1, 3], [2, 3]], dtype=np.int32)

    metrics = simulate_trace(
        positions=positions,
        buffer_size=2,
        policy_name="oracle_next_use",
        kv_bytes_per_token=8,
        seed=1,
    )

    assert metrics["total_requests"] == 6
    assert metrics["misses"] <= 4
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_simulator.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'kvbuffer.simulator'`.

- [ ] **Step 3: Implement metrics module**

Create `src/kvbuffer/metrics.py`:

```python
from __future__ import annotations

import numpy as np

from kvbuffer.config import SimulatorCosts


def summarize_metrics(
    total_requests: int,
    hits: int,
    misses: int,
    evictions: int,
    unique_positions: int,
    misses_per_step: list[int],
    kv_bytes_per_token: int,
    costs: SimulatorCosts,
) -> dict[str, float | int]:
    misses_array = np.asarray(misses_per_step, dtype=np.float64)
    hit_rate = hits / total_requests if total_requests else 0.0
    latency_proxy = (
        hits * costs.hit_cost
        + misses * costs.ddr_load_cost
        + evictions * costs.eviction_cost
    )
    return {
        "total_requests": int(total_requests),
        "hits": int(hits),
        "misses": int(misses),
        "hit_rate": float(hit_rate),
        "ddr_loads": int(misses),
        "evictions": int(evictions),
        "unique_positions_requested": int(unique_positions),
        "estimated_ddr_bytes": int(misses * kv_bytes_per_token),
        "mean_misses_per_step": float(misses_array.mean()) if misses_array.size else 0.0,
        "misses_per_step_p50": float(np.percentile(misses_array, 50)) if misses_array.size else 0.0,
        "misses_per_step_p95": float(np.percentile(misses_array, 95)) if misses_array.size else 0.0,
        "misses_per_step_p99": float(np.percentile(misses_array, 99)) if misses_array.size else 0.0,
        "latency_proxy": float(latency_proxy),
    }
```

- [ ] **Step 4: Implement simulator module**

Create `src/kvbuffer/simulator.py`:

```python
from __future__ import annotations

import numpy as np

from kvbuffer.config import SimulatorCosts
from kvbuffer.metrics import summarize_metrics
from kvbuffer.policies import create_policy


def simulate_trace(
    positions: np.ndarray,
    buffer_size: int,
    policy_name: str,
    kv_bytes_per_token: int,
    seed: int,
    costs: SimulatorCosts | None = None,
) -> dict[str, float | int]:
    if positions.ndim != 2:
        raise ValueError("positions must be a 2-D array")
    if buffer_size <= 0:
        raise ValueError("buffer_size must be positive")
    if kv_bytes_per_token <= 0:
        raise ValueError("kv_bytes_per_token must be positive")

    costs = costs or SimulatorCosts()
    policy = create_policy(policy_name, seed=seed, trace_positions=positions.tolist())
    buffer: set[int] = set()
    hits = 0
    misses = 0
    evictions = 0
    misses_per_step: list[int] = []
    unique_requested: set[int] = set()

    for step, row in enumerate(positions):
        step_misses = 0
        for raw_position in row:
            position = int(raw_position)
            unique_requested.add(position)
            if position in buffer:
                hits += 1
                policy.on_access(position, step=step, hit=True)
                continue

            misses += 1
            step_misses += 1
            if len(buffer) >= buffer_size:
                victim = policy.evict(buffer, step=step)
                buffer.remove(victim)
                evictions += 1
            buffer.add(position)
            policy.on_load(position, step=step)
            policy.on_access(position, step=step, hit=False)
        misses_per_step.append(step_misses)

    return summarize_metrics(
        total_requests=int(positions.size),
        hits=hits,
        misses=misses,
        evictions=evictions,
        unique_positions=len(unique_requested),
        misses_per_step=misses_per_step,
        kv_bytes_per_token=kv_bytes_per_token,
        costs=costs,
    )
```

- [ ] **Step 5: Run tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_simulator.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit checkpoint when in a git repository**

```bash
git add src/kvbuffer/metrics.py src/kvbuffer/simulator.py tests/test_simulator.py
git commit -m "feat: add buffer simulator metrics"
```

## Task 10: Command-Line Scripts

**Files:**
- Create: `scripts/generate_dataset.py`
- Create: `scripts/inspect_token.py`
- Create: `scripts/run_simulation.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Create `tests/test_cli.py`:

```python
import json
import subprocess
import sys


def test_generate_inspect_and_simulate_cli_flow(tmp_path):
    dataset = tmp_path / "tiny"

    generate = subprocess.run(
        [
            sys.executable,
            "scripts/generate_dataset.py",
            "--preset",
            "tiny",
            "--output",
            str(dataset),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "manifest.json" in generate.stdout

    inspect = subprocess.run(
        [
            sys.executable,
            "scripts/inspect_token.py",
            "--dataset",
            str(dataset),
            "--position",
            "12",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inspected = json.loads(inspect.stdout)
    assert inspected["position"] == 12
    assert "token_id" in inspected
    assert inspected["kv_shape"] == [576]

    simulate = subprocess.run(
        [
            sys.executable,
            "scripts/run_simulation.py",
            "--dataset",
            str(dataset),
            "--policy",
            "lru",
            "--buffer-size",
            "512",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(simulate.stdout)
    assert metrics["total_requests"] == 8192
    assert 0.0 <= metrics["hit_rate"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_cli.py -v
```

Expected: FAIL because `scripts/generate_dataset.py` does not exist.

- [ ] **Step 3: Implement generate dataset script**

Create `scripts/generate_dataset.py`:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvbuffer.config import deepseek_v3_mla_profile, get_preset
from kvbuffer.dataset import generate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate KV buffer experiment dataset")
    parser.add_argument("--preset", choices=["tiny", "full"], default="tiny")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest = generate_dataset(
        Path(args.output),
        preset=get_preset(args.preset),
        profile=deepseek_v3_mla_profile(),
    )
    print(json.dumps({"manifest": str(Path(args.output) / "manifest.json"), "preset": manifest["preset"]["name"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Implement inspect token script**

Create `scripts/inspect_token.py`:

```python
from __future__ import annotations

import argparse
import json

from kvbuffer.dataset import DatasetReader


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect token metadata and KV shape")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--position", required=True, type=int)
    args = parser.parse_args()

    reader = DatasetReader(args.dataset)
    record = reader.token_record(args.position)
    record["kv_shape"] = list(reader.kv(args.position).shape)
    print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Implement simulation script**

Create `scripts/run_simulation.py`:

```python
from __future__ import annotations

import argparse
import json

from kvbuffer.dataset import DatasetReader
from kvbuffer.simulator import simulate_trace


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NPU buffer simulation")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--policy",
        choices=["lru", "lfu", "fifo", "random", "oracle_next_use"],
        default="lru",
    )
    parser.add_argument("--buffer-size", required=True, type=int)
    args = parser.parse_args()

    reader = DatasetReader(args.dataset)
    positions = reader.requests["positions"]
    kv_bytes_per_token = reader.model_profile.kv_width * 2
    metrics = simulate_trace(
        positions=positions,
        buffer_size=args.buffer_size,
        policy_name=args.policy,
        kv_bytes_per_token=kv_bytes_per_token,
        seed=reader.preset.seed,
    )
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Run CLI tests to verify they pass**

Run:

```bash
source .venv/bin/activate
python -m pytest tests/test_cli.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit checkpoint when in a git repository**

```bash
git add scripts/generate_dataset.py scripts/inspect_token.py scripts/run_simulation.py tests/test_cli.py
git commit -m "feat: add dataset and simulation cli"
```

## Task 11: End-To-End Verification And Documentation Check

**Files:**
- Modify: `README.md`
- Test: full test suite and tiny CLI run

- [ ] **Step 1: Run all tests**

Run:

```bash
source .venv/bin/activate
python -m pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 2: Run tiny dataset generation manually**

Run:

```bash
source .venv/bin/activate
python scripts/generate_dataset.py --preset tiny --output datasets/tiny
```

Expected: stdout JSON contains `datasets/tiny/manifest.json`, and `datasets/tiny` contains `manifest.json`, `text.jsonl`, `tokens.npy`, `token_index.npy`, `kv_cache.dat`, and `requests.npz`.

- [ ] **Step 3: Inspect a token manually**

Run:

```bash
source .venv/bin/activate
python scripts/inspect_token.py --dataset datasets/tiny --position 12
```

Expected: stdout JSON contains `"position": 12`, `"token_id"`, `"role"`, and `"kv_shape": [576]`.

- [ ] **Step 4: Run at least two simulator policies manually**

Run:

```bash
source .venv/bin/activate
python scripts/run_simulation.py --dataset datasets/tiny --policy lru --buffer-size 512
python scripts/run_simulation.py --dataset datasets/tiny --policy oracle_next_use --buffer-size 512
```

Expected: both commands print compact JSON with `total_requests`, `hits`, `misses`, `hit_rate`, `ddr_loads`, `evictions`, and `estimated_ddr_bytes`.

- [ ] **Step 5: Confirm full preset command starts from portable code path**

Run:

```bash
source .venv/bin/activate
python scripts/generate_dataset.py --preset full --output datasets/full_128k
```

Expected: command completes without network, GPU, NPU, CUDA, ROCm, or macOS-specific dependencies. The expected KV file size is about `131072 * 576 * 2 = 150994944` bytes.

- [ ] **Step 6: Update README with verified command outputs**

Modify `README.md` so the Quick Start section includes the exact commands from steps 2 through 4 and notes:

```markdown
## Linux/NPU Server Migration

Copy the repository and generated `datasets/` directory to the Linux server, create a Python 3.12 `.venv`, and run the same CLI commands. The first version does not import NPU runtime libraries; NPU integration can consume the generated token, trace, and mmap files later.
```

- [ ] **Step 7: Run all tests after README update**

Run:

```bash
source .venv/bin/activate
python -m pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 8: Commit checkpoint when in a git repository**

```bash
git add README.md pyproject.toml .gitignore src tests scripts
git commit -m "feat: complete kv buffer test framework"
```

## Self-Review

Spec coverage:

- Python 3.12 `.venv`: Task 1 and Task 11.
- Portable Linux/NPU migration path: Task 1 README and Task 11 README update.
- DeepSeek-V3-like model profile: Task 2.
- Local deterministic tokenizer: Task 3.
- Dialogue-like text data: Task 4.
- mmap mock KV data: Task 5.
- top-k access trace: Task 6.
- manifest, tokens, token index, requests, dataset reader: Task 7.
- LRU, LFU, FIFO, random, oracle baseline policies: Task 8.
- metrics and simulator: Task 9.
- generate, inspect, and simulate CLI: Task 10.
- end-to-end verification: Task 11.

Name consistency:

- Dataset generation function is `generate_dataset`.
- Dataset reader class is `DatasetReader`.
- Access trace array key is `positions`.
- Policy factory function is `create_policy`.
- Simulation function is `simulate_trace`.

Verification commands:

- Unit tests use `python -m pytest`.
- CLI tests use the current Python executable through `sys.executable`.
- Full preset generation is checked once after tiny tests pass.
