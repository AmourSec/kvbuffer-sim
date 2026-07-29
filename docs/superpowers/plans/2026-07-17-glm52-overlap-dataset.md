# GLM-5.2 KV 与时序重叠 Top-k 数据集实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 `kvbuffer` 中生成并回放一套使用官方 GLM-5.2 tokenizer、单层 BF16 KV、4096 轮逐轮严格重叠 top-k 的 128K 数据集。

**Architecture:** 保留现有 v1 DeepSeek/float16 数据路径，新增 schema v2 的 GLM-5.2 数据构建器。模型配置、BF16 位表示、真实剧本文本、年龄桶 trace 和验证器分别放在独立模块，最终由薄 CLI 组合；DatasetReader 和 backend 根据 manifest dtype 兼容两种格式。

**Tech Stack:** Python 3.12、NumPy 2.5.0、Transformers 5.12.0、pytest、NumPy memmap、PyTorch/torch_npu（仅 910C 服务器）

## Global Constraints

- 必须使用项目独立的 Python 3.12 `.venv`。
- GLM-5.2 tokenizer 固定为 `zai-org/GLM-5.2@f6142f127a14b58dc602592e996cd7d8ff139351`。
- 正式数据固定为 `seq_len=131072`、`topk=2048`、`decode_steps=4096`、`history_steps=10`。
- 单层 KV 固定为 `[131072, 576]`，逻辑 dtype 为 BF16，物理 memmap dtype 为 `uint16`。
- 每个正式 top-k row 必须无重复、只包含 `position < query_position`，并精确满足 1 至 10 轮累计重叠整数计数。
- 旧 v1 数据与 DeepSeek profile 必须继续工作；内置 replacement policy 保留直接
  `evict(residents, step)` 调用，backend 自定义策略入口迁移为
  `evict(residents, step, *, eligible_candidates=None)`，并可选实现每批一次的
  `begin_batch(...)/end_batch()` 候选索引生命周期。
- 单元测试和集成测试不得访问公网；仅最终真实数据构建允许下载来源和 tokenizer。
- 正式 artifact 重建使用现有四来源、缓存中的固定 tokenizer 和 `HF_HUB_OFFLINE=1`；
  构建环境由 `constraints/glm52-artifact.txt` 精确固定。
- 当前目录不是 Git 仓库，不执行 `git commit`；每个任务以目标测试和全量测试作为检查点。

## File Structure

- `src/kvbuffer/config.py`：GLM-5.2 profile、128K preset、向后兼容字段。
- `src/kvbuffer/bfloat16.py`：BF16 位模式转换。
- `src/kvbuffer/kv.py`：float16/BF16 memmap 创建与打开。
- `src/kvbuffer/overlap_trace.py`：年龄桶 top-k 生成。
- `src/kvbuffer/hf_tokenizer.py`：官方 fast tokenizer 适配器和延迟导入。
- `src/kvbuffer/glm52_text.py`：公版剧本元数据、解析、token corpus 构造。
- `src/kvbuffer/validation.py`：trace 与完整数据集验证、报告。
- `src/kvbuffer/glm52_dataset.py`：schema v2 数据集构建和 manifest。
- `src/kvbuffer/dataset.py`：v1/v2 DatasetReader 分派。
- `src/kvbuffer/backends/torch_npu.py`：BF16 NPU slot。
- `scripts/download_glm52_sources.py`：下载四部剧本。
- `scripts/generate_glm52_dataset.py`：构建 v2 数据集。
- `scripts/validate_dataset.py`：独立验证入口。
- `scripts/build_glm52_overlap_dataset.sh`：一键构建。
- `scripts/run_simulation.py`：把 logical dtype 传给 NPU backend。
- `scripts/check_torch_npu_backend.py`：BF16 smoke 选项。
- `tests/test_glm52_config.py`：profile/preset。
- `tests/test_bfloat16.py`：BF16 转换和 mmap。
- `tests/test_overlap_trace.py`：逐轮重叠约束。
- `tests/test_glm52_text.py`：剧本与 tokenizer adapter。
- `tests/test_validation.py`：独立重算与破坏检测。
- `tests/test_glm52_dataset.py`：v2 构建/读取。
- `tests/test_glm52_cli.py`：CLI 和 shell 编排。
- `tests/test_backends.py`：raw BF16 CPU/NPU backend。
- `README.md`：中文使用说明。

---

### Task 1: GLM-5.2 Profile、Preset 与可选依赖

**Files:**
- Modify: `src/kvbuffer/config.py`
- Modify: `pyproject.toml`
- Create: `tests/test_glm52_config.py`

**Interfaces:**
- Consumes: 现有 `ModelProfile`、`DatasetPreset`、`get_preset(name)`.
- Produces: `glm52_dsa_profile() -> ModelProfile` 和 `get_preset("glm52-128k")`.

- [ ] **Step 1: 写 profile 和 preset 的失败测试**

```python
from kvbuffer.config import glm52_dsa_profile, get_preset


def test_glm52_profile_matches_pinned_official_config():
    profile = glm52_dsa_profile()

    assert profile.name == "zai-org/GLM-5.2"
    assert profile.revision == "f6142f127a14b58dc602592e996cd7d8ff139351"
    assert profile.vocab_size == 154_880
    assert profile.n_layers == 78
    assert profile.n_heads == 64
    assert profile.n_kv_heads == 64
    assert profile.hidden_size == 6144
    assert profile.kv_lora_rank == 512
    assert profile.qk_rope_head_dim == 64
    assert profile.v_head_dim == 256
    assert profile.kv_width == 576
    assert profile.index_topk == 2048
    assert profile.index_topk_freq == 4
    assert profile.max_position_embeddings == 1_048_576
    assert profile.dtype == "bfloat16"


def test_glm52_128k_preset_has_history_and_consecutive_queries():
    preset = get_preset("glm52-128k")

    assert preset.seq_len == 131_072
    assert preset.topk == 2048
    assert preset.decode_steps == 4096
    assert preset.history_steps == 10
    assert preset.first_query_position == 126_976
    assert preset.buffer_size == 8192
```

- [ ] **Step 2: 运行测试并确认因缺少接口失败**

Run:

```bash
.venv/bin/pytest tests/test_glm52_config.py -q
```

Expected: collection fails because `glm52_dsa_profile` does not exist.

- [ ] **Step 3: 扩展兼容数据类并新增 profile/preset**

在 `ModelProfile` 的现有必填字段之后增加有默认值的字段，确保旧 manifest 仍能构造：

```python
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
    n_kv_heads: int | None = None
    hidden_size: int | None = None
    max_position_embeddings: int | None = None
    index_topk: int | None = None
    index_topk_freq: int | None = None
    revision: str | None = None


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    seq_len: int
    topk: int
    decode_steps: int
    buffer_size: int
    seed: int = 20260623
    history_steps: int = 0
    first_query_position: int | None = None


def glm52_dsa_profile() -> ModelProfile:
    return ModelProfile(
        name="zai-org/GLM-5.2",
        revision="f6142f127a14b58dc602592e996cd7d8ff139351",
        vocab_size=154_880,
        n_layers=78,
        n_heads=64,
        n_kv_heads=64,
        hidden_size=6144,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=256,
        max_position_embeddings=1_048_576,
        index_topk=2048,
        index_topk_freq=4,
        dtype="bfloat16",
    )
```

在 `PRESETS` 增加：

```python
"glm52-128k": DatasetPreset(
    name="glm52-128k",
    seq_len=131_072,
    topk=2048,
    decode_steps=4096,
    history_steps=10,
    first_query_position=126_976,
    buffer_size=8192,
    seed=20260717,
),
```

在 `pyproject.toml` 增加：

```toml
glm52 = [
  "transformers==5.12.0",
]
```

- [ ] **Step 4: 运行新旧配置测试**

Run:

```bash
.venv/bin/pytest tests/test_config.py tests/test_glm52_config.py -q
```

Expected: all tests pass.

- [ ] **Step 5: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all existing and new tests pass.

---

### Task 2: BF16 位模式与 Memmap

**Files:**
- Create: `src/kvbuffer/bfloat16.py`
- Modify: `src/kvbuffer/kv.py`
- Create: `tests/test_bfloat16.py`
- Modify: `tests/test_kv.py`

**Interfaces:**
- Consumes: `ModelProfile.dtype`, token 数组和现有 `create_kv_memmap`.
- Produces: `float32_to_bf16_bits`, `bf16_bits_to_float32`，以及支持 `logical_dtype` 的 `open_kv_memmap`.

- [ ] **Step 1: 写 BF16 转换失败测试**

```python
import numpy as np

from kvbuffer.bfloat16 import bf16_bits_to_float32, float32_to_bf16_bits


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
```

- [ ] **Step 2: 运行测试并确认模块缺失**

Run:

```bash
.venv/bin/pytest tests/test_bfloat16.py -q
```

Expected: import fails for `kvbuffer.bfloat16`.

- [ ] **Step 3: 实现 BF16 位转换**

```python
from __future__ import annotations

import numpy as np


def float32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    raw = array.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((raw >> np.uint32(16)) & np.uint32(1))
    return ((raw + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    array = np.asarray(bits, dtype=np.uint16)
    raw = array.astype(np.uint32) << np.uint32(16)
    return raw.view(np.float32)
```

- [ ] **Step 4: 写 BF16 memmap 失败测试**

```python
import numpy as np

from kvbuffer.bfloat16 import bf16_bits_to_float32
from kvbuffer.config import glm52_dsa_profile
from kvbuffer.kv import create_kv_memmap, open_kv_memmap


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
```

- [ ] **Step 5: 扩展 KV 创建和打开逻辑**

保留原 float16 分支，在 `create_kv_memmap` 中增加：

```python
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
```

把打开接口改为：

```python
def open_kv_memmap(
    path: str | Path,
    seq_len: int,
    kv_width: int,
    logical_dtype: str = "float16",
) -> np.memmap:
    storage_dtype = np.uint16 if logical_dtype == "bfloat16" else np.float16
    if logical_dtype not in {"float16", "bfloat16"}:
        raise ValueError(f"unsupported logical dtype: {logical_dtype}")
    expected_bytes = seq_len * kv_width * np.dtype(storage_dtype).itemsize
    # 保留现有文件存在和字节数检查。
    return np.memmap(path, dtype=storage_dtype, mode="r", shape=(seq_len, kv_width))
```

- [ ] **Step 6: 运行 BF16 和旧 float16 测试**

Run:

```bash
.venv/bin/pytest tests/test_bfloat16.py tests/test_kv.py -q
```

Expected: all tests pass, existing float16 behavior unchanged.

- [ ] **Step 7: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 3: 年龄桶 Top-k Trace

**Files:**
- Create: `src/kvbuffer/overlap_trace.py`
- Create: `tests/test_overlap_trace.py`

**Interfaces:**
- Consumes: `tokens: np.ndarray`, `segment_ids: np.ndarray`, preset 参数和 seed.
- Produces: `OverlapTrace`、`OverlapTargets`、`generate_overlap_trace(...)`.

- [ ] **Step 1: 写目标计数和逐轮约束失败测试**

```python
import numpy as np

from kvbuffer.overlap_trace import (
    DEFAULT_OVERLAP_RATIOS,
    OverlapTargets,
    generate_overlap_trace,
)


def test_default_targets_convert_to_exact_2048_counts():
    targets = OverlapTargets.from_ratios(2048, DEFAULT_OVERLAP_RATIOS)

    assert targets.cumulative_counts == (717, 1270, 1556, 1618, 1659, 1700, 1710, 1731, 1759, 1761)
    assert targets.age_counts == (717, 553, 286, 62, 41, 41, 10, 21, 28, 2, 287)
    assert sum(targets.age_counts) == 2048


def test_every_formal_row_matches_all_overlap_counts_and_is_causal():
    seq_len = 4096
    topk = 100
    decode_steps = 32
    first_query = seq_len - decode_steps
    tokens = np.arange(seq_len, dtype=np.uint32) % 251
    segment_ids = np.arange(seq_len, dtype=np.int32) // 32
    targets = OverlapTargets.from_ratios(topk, DEFAULT_OVERLAP_RATIOS)

    trace = generate_overlap_trace(
        tokens=tokens,
        segment_ids=segment_ids,
        topk=topk,
        decode_steps=decode_steps,
        history_steps=10,
        first_query_position=first_query,
        targets=targets,
        seed=11,
    )

    assert trace.positions.shape == (decode_steps, topk)
    assert trace.history_positions.shape == (10, topk)
    for row, query in zip(trace.positions, trace.query_positions, strict=True):
        assert np.unique(row).size == topk
        assert np.all(row < query)

    combined = np.concatenate([trace.history_positions, trace.positions], axis=0)
    for row_index in range(10, combined.shape[0]):
        current = set(combined[row_index].tolist())
        for window, expected in enumerate(targets.cumulative_counts, start=1):
            previous_union = set().union(
                *(set(combined[row_index - lag].tolist()) for lag in range(1, window + 1))
            )
            assert len(current & previous_union) == expected
```

- [ ] **Step 2: 运行测试并确认模块缺失**

Run:

```bash
.venv/bin/pytest tests/test_overlap_trace.py -q
```

Expected: import fails for `kvbuffer.overlap_trace`.

- [ ] **Step 3: 实现目标数据类**

```python
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


DEFAULT_OVERLAP_RATIOS = (0.35, 0.62, 0.76, 0.79, 0.81, 0.83, 0.835, 0.845, 0.859, 0.86)


@dataclass(frozen=True)
class OverlapTargets:
    topk: int
    ratios: tuple[float, ...]
    cumulative_counts: tuple[int, ...]
    age_counts: tuple[int, ...]

    @classmethod
    def from_ratios(cls, topk: int, ratios: tuple[float, ...]) -> "OverlapTargets":
        if topk <= 0 or not ratios:
            raise ValueError("topk and ratios must be non-empty and positive")
        if any(value < 0.0 or value > 1.0 for value in ratios):
            raise ValueError("overlap ratios must be within [0, 1]")
        if any(right < left for left, right in zip(ratios, ratios[1:])):
            raise ValueError("overlap ratios must be non-decreasing")
        cumulative = tuple(int(round(topk * value)) for value in ratios)
        exact_ages = (cumulative[0],) + tuple(
            cumulative[index] - cumulative[index - 1] for index in range(1, len(cumulative))
        )
        cold = topk - cumulative[-1]
        return cls(topk, ratios, cumulative, exact_ages + (cold,))


@dataclass(frozen=True)
class OverlapTrace:
    positions: np.ndarray
    scores: np.ndarray
    reuse_age: np.ndarray
    query_positions: np.ndarray
    history_positions: np.ndarray
    history_query_positions: np.ndarray
```

- [ ] **Step 4: 实现稳定评分和年龄桶选择**

实现以下私有辅助函数：

```python
def _stable_uniform(seed: int, step: int, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint64)
    with np.errstate(over="ignore"):
        payload = (
            values * np.uint64(0x9E3779B185EBCA87)
            + np.uint64(seed) * np.uint64(0xD1B54A32D192ED03)
            + np.uint64(step + 1) * np.uint64(0x94D049BB133111EB)
        )
        payload ^= payload >> np.uint64(30)
        payload *= np.uint64(0xBF58476D1CE4E5B9)
        payload ^= payload >> np.uint64(27)
        payload *= np.uint64(0x94D049BB133111EB)
        payload ^= payload >> np.uint64(31)
    return ((payload >> np.uint64(11)).astype(np.float64) / float(1 << 53)).astype(np.float32)


def _candidate_scores(
    positions: np.ndarray,
    query: int,
    step: int,
    seed: int,
    token_ids: np.ndarray,
    segment_ids: np.ndarray,
) -> np.ndarray:
    static_keys = (
        positions.astype(np.uint64)
        ^ (token_ids[positions].astype(np.uint64) << np.uint64(32))
    )
    static_u = np.maximum(_stable_uniform(seed, -1, static_keys), np.float32(1e-7))
    static = np.minimum(-np.log(static_u), np.float32(8.0))
    segment_count = max(1, int(segment_ids.max()) + 1)
    active_segment = (max(0, step) // 64) % segment_count
    phase = np.exp(-np.abs(segment_ids[positions] - active_segment) / np.float32(4.0))
    distance = query - positions
    recency = 1.0 - np.log1p(distance) / np.log1p(np.float32(query))
    jitter = _stable_uniform(seed, step, positions) * 2.0 - 1.0
    return (
        static
        + np.float32(1.5) * phase
        + np.float32(0.25) * recency
        + np.float32(0.01) * jitter
    ).astype(np.float32)


def _take_best(
    candidates: np.ndarray,
    count: int,
    score_fn,
) -> tuple[np.ndarray, np.ndarray]:
    if count == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if candidates.size < count:
        raise ValueError(f"age bucket has {candidates.size} candidates but needs {count}")
    scores = score_fn(candidates)
    chosen_indices = np.argpartition(scores, -count)[-count:]
    chosen = candidates[chosen_indices].astype(np.int32, copy=False)
    chosen_scores = scores[chosen_indices]
    order = np.lexsort((chosen, -chosen_scores))
    return chosen[order], chosen_scores[order]
```

`generate_overlap_trace` 必须按以下顺序实现：

1. 校验 token/segment shape、query 范围和 `history_steps == len(targets.ratios)`.
2. 创建 `last_seen`，初值为极小负数。
3. 依次生成 10 个 history rows 和 4096 个正式 rows。
4. 对年龄 `d`，从 `rows[-d]` 中筛选 `last_seen[position] == step-d`.
5. history 阶段只取已有年龄，其余配额并入冷桶。
6. 冷桶候选满足 `position < query` 且 `last_seen < step-10`.
7. 合并各桶后按 score 降序稳定排序。
8. 在更新 `last_seen` 之前计算正式 row 的 `reuse_age`。
9. 更新 `last_seen[selected] = step`.
10. 返回正式数组和 history 数组。

- [ ] **Step 5: 增加确定性、score 顺序和非法参数测试**

```python
def test_overlap_trace_is_deterministic_and_scores_are_descending():
    tokens = np.arange(2048, dtype=np.uint32)
    segments = np.arange(2048, dtype=np.int32) // 16
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    kwargs = dict(
        tokens=tokens,
        segment_ids=segments,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
        seed=19,
    )

    first = generate_overlap_trace(**kwargs)
    second = generate_overlap_trace(**kwargs)

    np.testing.assert_array_equal(first.positions, second.positions)
    np.testing.assert_array_equal(first.reuse_age, second.reuse_age)
    assert np.all(first.scores[:, :-1] >= first.scores[:, 1:])


def test_different_seed_changes_positions_but_not_overlap_quotas():
    tokens = np.arange(2048, dtype=np.uint32)
    segments = np.arange(2048, dtype=np.int32) // 16
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    kwargs = dict(
        tokens=tokens,
        segment_ids=segments,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
    )

    first = generate_overlap_trace(seed=19, **kwargs)
    second = generate_overlap_trace(seed=20, **kwargs)

    assert not np.array_equal(first.positions, second.positions)
    assert np.array_equal(
        np.bincount(first.reuse_age.ravel(), minlength=11),
        np.bincount(second.reuse_age.ravel(), minlength=11),
    )
```

- [ ] **Step 6: 运行 trace 测试**

Run:

```bash
.venv/bin/pytest tests/test_overlap_trace.py -q
```

Expected: all tests pass.

- [ ] **Step 7: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 4: 官方 Tokenizer 适配与公版剧本 Corpus

**Files:**
- Create: `src/kvbuffer/hf_tokenizer.py`
- Create: `src/kvbuffer/glm52_text.py`
- Create: `tests/test_glm52_text.py`

**Interfaces:**
- Consumes: 官方或测试 fast tokenizer、UTF-8 剧本文本。
- Produces: `HfTokenizerAdapter`、`PublicTextSource`、`SourceSegment`、`TokenizedCorpus`、`build_tokenized_corpus`.

- [ ] **Step 1: 写 tokenizer adapter 失败测试**

```python
from types import SimpleNamespace

from kvbuffer.hf_tokenizer import HfTokenizerAdapter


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
        return {"input_ids": list(range(10, 10 + len(pieces))), "offset_mapping": offsets}

    def save_pretrained(self, output):
        return (str(output),)


def test_hf_adapter_returns_ids_pieces_and_offsets():
    adapter = HfTokenizerAdapter(FakeFastTokenizer(), model_id="fake", revision="r1")

    encoded = adapter.encode_with_offsets("ALGERNON: Good morning")

    assert [item.token_id for item in encoded] == [10, 11, 12]
    assert [item.piece for item in encoded] == ["ALGERNON:", "Good", "morning"]
    assert [(item.start, item.end) for item in encoded] == [(0, 9), (10, 14), (15, 22)]
```

- [ ] **Step 2: 运行测试并确认模块缺失**

Run:

```bash
.venv/bin/pytest tests/test_glm52_text.py -q
```

Expected: import fails for `kvbuffer.hf_tokenizer`.

- [ ] **Step 3: 实现延迟导入 adapter**

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from kvbuffer.tokenizer import EncodedToken


class HfTokenizerAdapter:
    def __init__(self, tokenizer: Any, model_id: str, revision: str) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("GLM-5.2 tokenizer must be a fast tokenizer")
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.vocab_size = int(tokenizer.vocab_size)

    @classmethod
    def from_pretrained(cls, model_id: str, revision: str) -> "HfTokenizerAdapter":
        try:
            from transformers import AutoTokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError('install the "glm52" optional dependency') from exc
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            use_fast=True,
        )
        return cls(tokenizer, model_id=model_id, revision=revision)

    def encode_with_offsets(self, text: str) -> list[EncodedToken]:
        result = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        return [
            EncodedToken(
                token_id=int(token_id),
                piece=text[int(start):int(end)],
                start=int(start),
                end=int(end),
            )
            for token_id, (start, end) in zip(
                result["input_ids"],
                result["offset_mapping"],
                strict=True,
            )
        ]

    def save_pretrained(self, output: str | Path) -> None:
        Path(output).mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(output)
```

- [ ] **Step 4: 写剧本解析与 corpus 失败测试**

```python
import numpy as np
import pytest

from kvbuffer.glm52_text import (
    PublicTextSource,
    build_tokenized_corpus,
    parse_play_source,
)
from kvbuffer.hf_tokenizer import HfTokenizerAdapter


SOURCE = PublicTextSource(
    source_id="fixture",
    ebook_id=1,
    title="Fixture Play",
    author="Human Author",
    url="https://example.invalid/fixture.txt",
)


def test_play_parser_preserves_speakers_and_human_text():
    text = """
*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
ALGERNON. Did you hear what I was playing?
LANE. I did not think it polite to listen, sir.
*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***
"""
    segments = parse_play_source(text, SOURCE, conversation_id=0)

    assert [item.speaker for item in segments] == ["ALGERNON", "LANE"]
    assert "Did you hear" in segments[0].text


def test_tokenized_corpus_has_exact_length_and_global_offsets():
    segments = parse_play_source(
        "*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n"
        "ALGERNON. one two three four\n"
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
    for row in corpus.token_index:
        piece = corpus.text[int(row["char_start"]):int(row["char_end"])]
        assert piece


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
```

- [ ] **Step 5: 实现来源、片段和 token corpus**

在 `glm52_text.py` 定义：

```python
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


@dataclass(frozen=True)
class TokenizedCorpus:
    text: str
    segments: list[dict[str, Any]]
    tokens: np.ndarray
    token_index: np.ndarray
```

定义固定来源：

```python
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
```

`parse_play_source` 使用 Gutenberg START/END marker 截取正文，以段落为单位识别
`NAME.`、`NAME:`、`NAME [stage]` 和 Shakespeare 缩写；无法识别 speaker 的正文段落
标为 `STAGE`，但不删除文本。

`build_tokenized_corpus` 对每个片段构造 `f"{speaker}: {text}\n"`，逐片段调用 adapter，
累积全局 offset；达到 `seq_len` 时在 token 边界停止。若来源耗尽，抛出：

```python
raise ValueError(
    f"real dialogue only produced {len(tokens)} tokens; required {seq_len}"
)
```

- [ ] **Step 6: 运行文本和 tokenizer 测试**

Run:

```bash
.venv/bin/pytest tests/test_glm52_text.py tests/test_tokenizer.py tests/test_dialogue.py -q
```

Expected: all tests pass.

- [ ] **Step 7: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 5: Trace 独立验证与报告

**Files:**
- Create: `src/kvbuffer/validation.py`
- Create: `tests/test_validation.py`

**Interfaces:**
- Consumes: `OverlapTrace` 数组、query positions、target counts 和 seq_len.
- Produces: `analyze_overlap_trace(...) -> dict[str, Any]`、`assert_valid_overlap_report(report)`.

- [ ] **Step 1: 写重新计算和破坏检测失败测试**

```python
import dataclasses

import numpy as np
import pytest

from kvbuffer.overlap_trace import DEFAULT_OVERLAP_RATIOS, OverlapTargets, generate_overlap_trace
from kvbuffer.validation import analyze_overlap_trace, assert_valid_overlap_report


def make_trace():
    seq_len = 2048
    targets = OverlapTargets.from_ratios(64, DEFAULT_OVERLAP_RATIOS)
    trace = generate_overlap_trace(
        tokens=np.arange(seq_len, dtype=np.uint32),
        segment_ids=np.arange(seq_len, dtype=np.int32) // 16,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        targets=targets,
        seed=3,
    )
    return trace, targets


def test_validator_recomputes_every_overlap_count():
    trace, targets = make_trace()

    report = analyze_overlap_trace(trace, targets, seq_len=2048)

    assert report["ok"] is True
    assert report["duplicate_count"] == 0
    assert report["causal_violation_count"] == 0
    assert report["out_of_range_count"] == 0
    assert all(item["failing_rows"] == 0 for item in report["windows"])


def test_validator_detects_future_position_without_trusting_reuse_age():
    trace, targets = make_trace()
    positions = np.array(trace.positions, copy=True)
    positions[0, 0] = trace.query_positions[0]
    broken = dataclasses.replace(trace, positions=positions)

    report = analyze_overlap_trace(broken, targets, seq_len=2048)

    assert report["ok"] is False
    assert report["causal_violation_count"] == 1
    with pytest.raises(ValueError, match="overlap trace validation failed"):
        assert_valid_overlap_report(report)
```

- [ ] **Step 2: 运行测试并确认模块缺失**

Run:

```bash
.venv/bin/pytest tests/test_validation.py -q
```

Expected: import fails for `kvbuffer.validation`.

- [ ] **Step 3: 实现基于 last_seen 的独立验证**

`analyze_overlap_trace` 必须：

1. 校验所有数组 shape 和 dtype。
2. 将 history logical steps 设为 `-10..-1`，依次更新 `last_seen`.
3. 对每个正式 row，在更新状态前计算 `age = step-last_seen[position]`.
4. 用 `1 <= age <= k` 重新计算每个 window 的命中计数。
5. 用重新计算的 age 检查 `reuse_age`，其中大于 10 或从未出现映射为 0。
6. 统计 duplicate、越界和 `position >= query`.
7. 输出每个 window 的 target count、mean/min/max count、max error 和 failing rows。

返回结构必须包含：

```python
{
    "ok": bool,
    "rows": int,
    "topk": int,
    "duplicate_count": int,
    "causal_violation_count": int,
    "out_of_range_count": int,
    "reuse_age_mismatch_count": int,
    "unique_positions": int,
    "windows": [
        {
            "k": int,
            "target_count": int,
            "mean_count": float,
            "min_count": int,
            "max_count": int,
            "max_abs_error": int,
            "failing_rows": int,
            "first_failing_rows": list[int],
        }
    ],
}
```

`assert_valid_overlap_report` 在 `ok` 为 false 时抛出包含所有非零错误计数的
`ValueError`.

- [ ] **Step 4: 运行验证器测试**

Run:

```bash
.venv/bin/pytest tests/test_validation.py tests/test_overlap_trace.py -q
```

Expected: all tests pass.

- [ ] **Step 5: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 6: Schema v2 数据构建与 DatasetReader

**Files:**
- Create: `src/kvbuffer/glm52_dataset.py`
- Modify: `src/kvbuffer/dataset.py`
- Create: `tests/test_glm52_dataset.py`
- Modify: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `TokenizedCorpus`、GLM profile/preset、BF16 KV、OverlapTrace 和 validator.
- Produces: `build_glm52_dataset(...) -> dict[str, Any]`、v1/v2 `DatasetReader`.

- [ ] **Step 1: 写小型 v2 数据构建失败测试**

```python
import json
from pathlib import Path

import numpy as np
import pytest

from kvbuffer.config import DatasetPreset, glm52_dsa_profile
from kvbuffer.dataset import DatasetReader
from kvbuffer.glm52_dataset import build_glm52_dataset
from kvbuffer.glm52_text import PublicTextSource, parse_play_source
from kvbuffer.hf_tokenizer import HfTokenizerAdapter


class FakeFastTokenizer:
    is_fast = True
    vocab_size = 1000

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        pieces = text.split()
        offsets = []
        cursor = 0
        for piece in pieces:
            start = text.index(piece, cursor)
            offsets.append((start, start + len(piece)))
            cursor = start + len(piece)
        return {
            "input_ids": [10 + index for index in range(len(pieces))],
            "offset_mapping": offsets,
        }

    def save_pretrained(self, output):
        Path(output, "tokenizer_config.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def built_v2_dataset(tmp_path):
    source = PublicTextSource("fixture", 1, "Fixture", "Human", "https://example.invalid")
    repeated = "\n".join(
        f"SPEAKER. line number {index} with enough human dialogue words"
        for index in range(300)
    )
    segments = parse_play_source(repeated, source, conversation_id=0)
    tokenizer = HfTokenizerAdapter(FakeFastTokenizer(), "fake", "r1")
    preset = DatasetPreset(
        name="glm52-test",
        seq_len=2048,
        topk=64,
        decode_steps=16,
        history_steps=10,
        first_query_position=2032,
        buffer_size=128,
        seed=5,
    )
    output = tmp_path / "dataset"

    build_glm52_dataset(
        output,
        segments=segments,
        tokenizer=tokenizer,
        preset=preset,
        profile=glm52_dsa_profile(),
    )
    return output


def test_build_and_read_v2_glm52_dataset(built_v2_dataset):
    output = built_v2_dataset
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 2
    assert manifest["model"]["dtype"] == "bfloat16"
    assert (output / "kv_cache.bf16").stat().st_size == 2048 * 576 * 2
    with DatasetReader(output) as reader:
        assert reader.logical_dtype == "bfloat16"
        assert reader.kv_cache.dtype == np.uint16
        assert reader.requests["positions"].shape == (16, 64)
        record = reader.token_record(0)
        assert record["piece"]
        assert record["source_title"] == "Fixture"
```

- [ ] **Step 2: 运行测试并确认构建器缺失**

Run:

```bash
.venv/bin/pytest tests/test_glm52_dataset.py -q
```

Expected: import fails for `kvbuffer.glm52_dataset`.

- [ ] **Step 3: 实现文件 hash、dataset ID 和临时目录构建**

在 `glm52_dataset.py` 定义：

```python
def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_dataset_id(
    *,
    preset: dict[str, Any],
    profile: dict[str, Any],
    sources: list[dict[str, Any]],
    tokenizer: dict[str, Any],
    generation: dict[str, Any],
    content_digests: dict[str, str],
) -> str:
    payload = json.dumps(
        {
            "schema_version": 2,
            "preset": preset,
            "profile": profile,
            "sources": sources,
            "tokenizer": tokenizer,
            "generation": generation,
            "content_digests": content_digests,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
```

`build_glm52_dataset` 签名固定为：

```python
def build_glm52_dataset(
    output_dir: str | Path,
    *,
    segments: list[SourceSegment],
    tokenizer: HfTokenizerAdapter,
    preset: DatasetPreset,
    profile: ModelProfile,
    source_records: list[dict[str, Any]] | None = None,
    force: bool = False,
) -> dict[str, Any]:
```

实现顺序：

1. 拒绝非 GLM/BF16 profile、非法 preset 和非空输出目录。
2. 在输出目录同级创建 `.<name>.building-<pid>`。
3. `build_tokenized_corpus`.
4. 写 `corpus.txt`、`text.jsonl`、`tokens.npy`、`token_index.npy`.
5. 保存 `tokenizer/`.
6. `create_kv_memmap(... profile=profile)`.
7. 从 token_index 取 `segment_id`，生成 overlap trace。
8. 写 `requests.npz`.
9. 调用 validator，写 `overlap_report.json`.
10. 用 preset buffer size 跑一次 `simulate_trace(... policy_name="lru")`，把结果写入 report
    的 `baseline_lru`，提供逐步 miss 分布的基础统计。
11. 对 corpus、segments、tokens、token_index 和六个 trace arrays 计算稳定逻辑摘要；
    将 schema/source allocation/trace/KV algorithm version 与完整参数写入 `generation`。
12. 用完整 canonical payload 计算 dataset ID，并计算所有非 manifest 文件 hash。
13. 写 `manifest.json`.
14. 重新打开并验证临时数据集；reader 从实际数组重算 content digests 和 ID。
15. 用 no-replace activation 激活；force replacement 对 captured target identity 做
    fail-closed 检查，并安全恢复并发对象。
16. 任意异常都只清理当前调用拥有的 temp/recovery path，不递归删除并发对象。

- [ ] **Step 4: 定义 v2 manifest 和 requests 写入**

`requests.npz` 必须使用：

```python
np.savez_compressed(
    requests_path,
    positions=trace.positions,
    scores=trace.scores,
    reuse_age=trace.reuse_age,
    query_positions=trace.query_positions,
    history_positions=trace.history_positions,
    history_query_positions=trace.history_query_positions,
)
```

manifest 至少写入：

```python
manifest = {
    "schema_version": 2,
    "dataset_id": dataset_id,
    "preset": preset.to_dict(),
    "model": profile.to_dict(),
    "tokenizer": {
        "model_id": tokenizer.model_id,
        "revision": tokenizer.revision,
        "snapshot": "tokenizer",
    },
    "sources": source_records or [],
    "generation": canonical_generation_parameters(...),
    "content_digests": canonical_content_digests(...),
    "kv": {
        "logical_dtype": "bfloat16",
        "storage_dtype": "uint16",
        "shape": [preset.seq_len, profile.kv_width],
        "row_bytes": profile.kv_width * 2,
        "file_bytes": preset.seq_len * profile.kv_width * 2,
        "chunk_size": 1024,
        "distribution": "clipped_normal_std_0.25",
        "numpy_version": np.__version__,
        "finite_check": {
            "total_values": int,
            "finite_values": int,
            "non_finite_values": int,
            "all_finite": True,
        },
    },
    "trace": {
        "target_ratios": list(DEFAULT_OVERLAP_RATIOS),
        "target_counts": list(targets.cumulative_counts),
        "age_counts": list(targets.age_counts),
    },
    "files": files,
    "file_hashes": file_hashes,
    "overlap_summary": report,
}
```

- [ ] **Step 5: 扩展 DatasetReader v2 分支**

在 reader 初始化时：

```python
self.schema_version = int(self.manifest.get("schema_version", 1))
self.logical_dtype = (
    self.manifest["kv"]["logical_dtype"]
    if self.schema_version == 2
    else self.model_profile.dtype
)
```

v2 分支：

- 使用 `V2_TOKEN_INDEX_DTYPE`.
- requests keys 为设计规定的六个 key。
- 校验 score/reuse age/history shape 和 dtype。
- 校验 `positions < query_positions[:, None]`.
- 使用 `open_kv_memmap(... logical_dtype=self.logical_dtype)`.
- 读取 `corpus.txt` 和 `text.jsonl` 到 segment 表。
- `token_record` 根据全局 offset 返回 `piece`，并通过 segment_id 合并来源信息。

v1 分支保持现有 dtype、`weights` 和 token_record 行为。

- [ ] **Step 6: 增加 hash/尾部字节/非法 requests 测试**

在 `tests/test_glm52_dataset.py` 增加：

```python
def test_v2_reader_rejects_future_topk_position(built_v2_dataset):
    requests_path = built_v2_dataset / "requests.npz"
    request = np.load(requests_path)
    positions = np.array(request["positions"], copy=True)
    positions[0, 0] = int(request["query_positions"][0])
    np.savez_compressed(
        requests_path,
        positions=positions,
        scores=request["scores"],
        reuse_age=request["reuse_age"],
        query_positions=request["query_positions"],
        history_positions=request["history_positions"],
        history_query_positions=request["history_query_positions"],
    )

    with pytest.raises(ValueError, match="causal"):
        DatasetReader(built_v2_dataset)
```

- [ ] **Step 7: 运行 v1/v2 数据集测试**

Run:

```bash
.venv/bin/pytest tests/test_dataset.py tests/test_glm52_dataset.py -q
```

Expected: all tests pass.

- [ ] **Step 8: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 7: 下载、生成、验证 CLI 与一键脚本

**Files:**
- Create: `scripts/download_glm52_sources.py`
- Create: `scripts/generate_glm52_dataset.py`
- Create: `scripts/validate_dataset.py`
- Create: `scripts/build_glm52_overlap_dataset.sh`
- Create: `tests/test_glm52_cli.py`
- Modify: `scripts/inspect_token.py`

**Interfaces:**
- Consumes: Task 4 至 Task 6 的模块。
- Produces: 可独立运行的下载、构建、验证和 token 查询工作流。

- [ ] **Step 1: 写 CLI 和 shell 编排失败测试**

```python
import subprocess
import sys
from pathlib import Path


def test_glm52_cli_help_is_available_without_network():
    for script in (
        "scripts/download_glm52_sources.py",
        "scripts/generate_glm52_dataset.py",
        "scripts/validate_dataset.py",
    ):
        result = subprocess.run(
            [sys.executable, script, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "usage:" in result.stdout.lower()


def test_build_script_runs_download_generate_and_validate():
    script = Path("scripts/build_glm52_overlap_dataset.sh")
    content = script.read_text(encoding="utf-8")

    assert "download_glm52_sources.py" in content
    assert "generate_glm52_dataset.py" in content
    assert "validate_dataset.py" in content
    assert "python3.12" in content or "sys.version_info" in content
```

- [ ] **Step 2: 运行测试并确认脚本缺失**

Run:

```bash
.venv/bin/pytest tests/test_glm52_cli.py -q
```

Expected: subprocess fails because scripts do not exist.

- [ ] **Step 3: 实现下载 CLI**

`download_glm52_sources.py`：

- `--output-dir` 默认 `data/sources/glm52-dialogue`.
- `--force` 显式覆盖单个已存在源文件。
- 逐个下载 `GLM52_DIALOGUE_SOURCES`.
- 每个响应按 UTF-8/UTF-8-SIG 解码验证。
- 写 `sources.json`，包含 title、author、ebook ID、URL、bytes 和 SHA-256。
- 每条 source record 同时写入 `license` 和网络响应的最终 URL。
- JSON stdout 返回 source count、目录和 manifest path。

网络函数使用可注入的：

```python
def download_sources(
    output_dir: Path,
    *,
    force: bool = False,
    opener=urlopen,
) -> list[dict[str, Any]]:
```

- [ ] **Step 4: 实现生成和验证 CLI**

`generate_glm52_dataset.py` 参数：

```text
--source-dir      默认 data/sources/glm52-dialogue
--output          默认 datasets/glm52-128k-overlap
--force
```

它加载 `sources.json` 和四个 UTF-8 文件，解析 segments，加载固定 revision tokenizer，
调用 `build_glm52_dataset`，stdout 打印 dataset ID、manifest、shape 和 report path。

`validate_dataset.py` 参数：

```text
--dataset         必填
--report-output   默认覆盖 dataset/overlap_report.json
```

它重新读取文件 hash、reader schema 和 top-k trace，调用 `analyze_overlap_trace`，stdout
打印完整 JSON；失败返回 exit code 2。

- [ ] **Step 5: 实现一键 shell**

```bash
#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3.12}"
SOURCE_DIR="${SOURCE_DIR:-data/sources/glm52-dialogue}"
OUTPUT="${OUTPUT:-datasets/glm52-128k-overlap}"

"${PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
"${PYTHON}" scripts/download_glm52_sources.py --output-dir "${SOURCE_DIR}"
"${PYTHON}" scripts/generate_glm52_dataset.py \
  --source-dir "${SOURCE_DIR}" \
  --output "${OUTPUT}"
"${PYTHON}" scripts/validate_dataset.py --dataset "${OUTPUT}"
```

通过 `chmod +x scripts/build_glm52_overlap_dataset.sh` 设置可执行位。

- [ ] **Step 6: 更新 inspect_token 输出 v2 字段**

v2 时 stdout 增加：

```python
{
    "piece": record["piece"],
    "speaker": record["speaker"],
    "source_title": record["source_title"],
    "logical_kv_dtype": reader.logical_dtype,
}
```

v1 输出保持兼容。

- [ ] **Step 7: 运行 CLI 测试**

Run:

```bash
.venv/bin/pytest tests/test_glm52_cli.py tests/test_cli.py tests/test_public_text_download.py -q
```

Expected: all tests pass without network.

- [ ] **Step 8: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 8: CPU 与 torch_npu BF16 Backend

**Files:**
- Modify: `src/kvbuffer/backends/torch_npu.py`
- Modify: `scripts/run_simulation.py`
- Modify: `scripts/check_torch_npu_backend.py`
- Modify: `scripts/run_910c_smoke.sh`
- Modify: `tests/test_backends.py`
- Modify: `tests/test_npu_scripts.py`

**Interfaces:**
- Consumes: raw `np.uint16` BF16 mmap 和 `DatasetReader.logical_dtype`.
- Produces: `TorchNpuKvBuffer(..., logical_dtype="bfloat16")` 和 BF16 910C smoke.

- [ ] **Step 1: 写 CPU raw BF16 复制测试**

```python
def test_cpu_backend_copies_raw_bfloat16_bits_without_conversion():
    kv_cache = np.arange(6 * 4, dtype=np.uint16).reshape(6, 4)
    backend = CpuKvBuffer(kv_cache=kv_cache, buffer_size=3, policy_name="lru", seed=1)

    result = backend.ensure_on_device(np.array([2, 4], dtype=np.int32))

    assert backend.kv_slots.dtype == np.uint16
    np.testing.assert_array_equal(result.topk_kv[0], kv_cache[2])
```

- [ ] **Step 2: 写 NPU dtype 选择失败测试**

把 torch dtype 选择提取为：

```python
def _torch_dtype_for(torch: Any, logical_dtype: str) -> Any:
    if logical_dtype == "float16":
        return torch.float16
    if logical_dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported logical dtype: {logical_dtype}")
```

测试：

```python
def test_torch_dtype_for_bfloat16():
    fake = SimpleNamespace(float16=object(), bfloat16=object())

    assert _torch_dtype_for(fake, "bfloat16") is fake.bfloat16
    with pytest.raises(ValueError, match="unsupported logical dtype"):
        _torch_dtype_for(fake, "float32")
```

- [ ] **Step 3: 运行测试并确认接口缺失**

Run:

```bash
.venv/bin/pytest tests/test_backends.py -q
```

Expected: import or constructor fails because dtype helper/argument is absent.

- [ ] **Step 4: 实现 BF16 NPU row reinterpret**

构造函数新增：

```python
logical_dtype: str = "float16"
```

并设置：

```python
self.logical_dtype = logical_dtype
self.dtype = _torch_dtype_for(self.torch, logical_dtype)
```

复制函数改为：

```python
def _copy_row_to_slot(self, position: int, slot: int) -> None:
    if self.logical_dtype == "bfloat16":
        row = np.array(self.kv_cache[position], dtype=np.uint16, copy=True)
        row_tensor = self.torch.from_numpy(row).view(self.torch.bfloat16)
        row_tensor = row_tensor.to(device=self.device)
    else:
        row = np.array(self.kv_cache[position], dtype=np.float16, copy=True)
        row_tensor = self.torch.from_numpy(row).to(
            device=self.device,
            dtype=self.torch.float16,
        )
    self.kv_slots[slot].copy_(row_tensor)
```

`run_simulation.py` 构造 NPU backend 时传：

```python
logical_dtype=reader.logical_dtype
```

- [ ] **Step 5: 扩展 910C smoke dtype 参数**

`check_torch_npu_backend.py` 新增：

```text
--dtype float16|bfloat16
```

BF16 时使用 `float32_to_bf16_bits` 生成 raw mmap fixture，并验证：

```python
str(backend.kv_slots.dtype) == "torch.bfloat16"
np.array_equal(
    result.topk_kv.detach().to("cpu").view(torch.uint16).numpy(),
    raw_source_rows,
)
```

`run_910c_smoke.sh` 默认使用正式 dataset、BF16、buffer 8192；缺少正式文件时失败。脚本先
运行独立 validator，再执行 raw-value probe 和正式 NPU replay，不生成 tiny fallback。

- [ ] **Step 6: 运行 backend 和脚本测试**

Run:

```bash
.venv/bin/pytest tests/test_backends.py tests/test_npu_scripts.py -q
```

Expected: local缺少 NPU 时仍返回结构化 runtime error，其余测试通过。

- [ ] **Step 7: 运行全量测试作为检查点**

Run:

```bash
.venv/bin/pytest -q
```

Expected: all tests pass.

---

### Task 9: 文档、最终 128K 数据、验证与服务器包

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-07-17-glm52-overlap-dataset-design.md` only if implementation reveals a verified incompatibility
- Create: `datasets/glm52-128k-overlap/`
- Create: `kvbuffer_glm52_910c_bundle.tar.gz`

**Interfaces:**
- Consumes: 全部实现和公网下载权限。
- Produces: 完整数据集、验证证据和可复制服务器包。

- [ ] **Step 1: 更新中文 README**

加入以下命令和边界说明：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,glm52]"
bash scripts/build_glm52_overlap_dataset.sh
python scripts/validate_dataset.py --dataset datasets/glm52-128k-overlap
python scripts/run_simulation.py \
  --dataset datasets/glm52-128k-overlap \
  --policy lru \
  --buffer-size 8192 \
  --backend cpu
```

README 必须明确：

- 文本和 token ID 真实，KV/top-k 是约束合成数据。
- KV 是单层 BF16，完整 78 层理论容量约 10.97 GiB。
- overlap 的分母是当前 top-k，不是 Jaccard。
- 910C backend 的命中 metadata 仍位于 CPU。

- [ ] **Step 2: 安装固定生成依赖**

Run:

```bash
.venv/bin/python -m pip install \
  -c constraints/glm52-artifact.txt \
  -e ".[dev,glm52]"
.venv/bin/python scripts/check_glm52_build_env.py
```

Expected: Python 3.12、`numpy==2.5.0`、`transformers==5.12.0` 均精确匹配。

- [ ] **Step 3: 运行完整自动化测试**

Run:

```bash
.venv/bin/python -m pytest -q
```

Expected: zero failures and no unexpected warnings.

- [ ] **Step 4: 构建真实 128K 数据**

Run:

```bash
HF_HUB_OFFLINE=1 OFFLINE=1 FORCE=1 PYTHON=.venv/bin/python \
  bash scripts/build_glm52_overlap_dataset.sh
```

Expected:

- 只使用现有四来源并重新校验完整 metadata/hash，不调用 downloader。
- 只使用缓存的固定官方 tokenizer，不访问网络。
- `datasets/glm52-128k-overlap/manifest.json` 存在。
- `kv_cache.bf16` 为 150994944 bytes。
- manifest/report 写入 finite gate、generation、content digests 和新的内容绑定 ID。
- 验证器 stdout 中 `ok` 为 true。

- [ ] **Step 5: 独立重新验证数据**

Run:

```bash
.venv/bin/python scripts/validate_dataset.py \
  --dataset datasets/glm52-128k-overlap
```

Expected:

```text
ok=true
rows=4096
duplicate_count=0
causal_violation_count=0
out_of_range_count=0
reuse_age_mismatch_count=0
```

所有 10 个 window 的 `failing_rows` 必须为 0。

- [ ] **Step 6: 查询 token 并跑 CPU 模拟**

Run:

```bash
.venv/bin/python scripts/inspect_token.py \
  --dataset datasets/glm52-128k-overlap \
  --position 126976
```

Expected: 输出 GLM token ID、英文 piece、speaker、source title、`kv_shape=[576]` 和
`logical_kv_dtype=bfloat16`.

Run:

```bash
.venv/bin/python scripts/run_simulation.py \
  --dataset datasets/glm52-128k-overlap \
  --policy lru \
  --buffer-size 8192 \
  --backend cpu
```

Expected: `total_requests=8388608`，backend 为 cpu，hit/miss/DDR bytes 指标完整。

- [ ] **Step 7: 生成并真实应用完整 patch**

patch 排除 egg-info、缓存与 binary dataset/artifact。复制初始基线后必须真实 apply，
由 helper 恢复 shell executable modes，再运行完整测试：

Run:

```bash
cp -a /tmp/kvbuffer-task1-base.XorqQz /tmp/kvbuffer-patch-check
.venv/bin/python scripts/apply_glm52_patch.py \
  --patch kvbuffer_glm52_changes.patch \
  --target /tmp/kvbuffer-patch-check
(cd /tmp/kvbuffer-patch-check && \
  /absolute/path/to/.venv/bin/python -m pytest -q)
```

- [ ] **Step 8: 构建 deterministic portable bundle**

packager 使用显式 payload allowlist、固定 tar/gzip metadata，并输出 size、SHA-256 和
逐成员 inventory；不使用平台 `tar` 命令：

Run:

```bash
.venv/bin/python scripts/package_glm52_release.py package \
  --root . \
  --output kvbuffer_glm52_910c_bundle.tar.gz
```

Expected: `kvbuffer_glm52_910c_bundle.inventory.json` 存在；Python `tarfile` 视图没有
任一 `._*` component、xattr sidecar、symlink、hardlink、path traversal、egg-info、
`.venv`、cache 或旧数据集。

- [ ] **Step 9: 最终 fresh verification**

Run:

```bash
.venv/bin/python scripts/package_glm52_release.py verify \
  --archive kvbuffer_glm52_910c_bundle.tar.gz \
  --inventory kvbuffer_glm52_910c_bundle.inventory.json \
  --extract-dir /tmp/kvbuffer-glm52-release-check \
  --python .venv/bin/python
```

Expected: portable safe extraction 完成；fresh 副本完整 pytest 通过，正式 validator
报告 `ok=true`，两个正式 shell entrypoint 均为 executable。

## Execution Notes

- 所有 production code 都必须先有对应失败测试并实际观察 RED，再写最小实现变 GREEN。
- 网络下载、pip 安装和最终真实数据构建可能需要 sandbox escalation；在执行到对应步骤时
  单独请求授权。
- 本地无法证明 910C `torch_npu` BF16 runtime 可用；交付物必须包含服务器 smoke 命令，
  本地只验证 guarded import 和 dtype 转换逻辑。
- 若官方 source URL 重定向，下载器必须记录最终响应 URL 和 SHA-256；不得静默换用非
  Project Gutenberg 内容。
