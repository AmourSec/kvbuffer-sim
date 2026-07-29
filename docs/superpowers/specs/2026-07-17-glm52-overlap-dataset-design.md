# GLM-5.2 KV 与时序重叠 Top-k 数据集设计

## 1. 目标

在现有 `kvbuffer` 项目中新增一套可重复生成、可 mmap 读取、可由 CPU/NPU backend
回放的数据集，用于评估 KV cache 从 DDR 加载到华为 Ascend 910C NPU buffer 的命中率、
替换策略和搬运开销。

本数据集不声称 KV 数值或 top-k 是 GLM-5.2 实际推理结果。它使用 GLM-5.2 的公开模型
规格、官方 tokenizer、真实人类作者的公版英文剧本文本，以及逐轮严格满足指定重叠率的
合成 top-k 访问轨迹。

必须满足：

- Python 3.12 独立虚拟环境。
- NumPy memmap 保存单层 KV。
- 文本 token 总数为 `131072`。
- 正式 query 数量为 `4096`。
- 每轮 top-k 大小为 `2048`。
- 每个正式 query 的 top-k 只包含严格位于其左侧的 token。
- 每个正式 query 都严格满足最近 1 至 10 轮 top-k 并集覆盖率。
- 数据生成结果可以整体复制到 Linux/Ascend 910C 服务器离线读取。

## 2. 非目标

- 不运行或下载 GLM-5.2 的 744B 模型权重。
- 不生成真实 Q、K、V 激活值或真实 DSA indexer 分数。
- 不在本地 macOS 环境验证 Ascend 910C 硬件性能。
- 不在本阶段生成全部 78 层、约 10.97 GiB 的 KV 文件。
- 不使用 top-k 分布推导模型质量或 attention 精度结论。

## 3. 官方模型规格

模型 profile 名称为 `zai-org/GLM-5.2`，tokenizer 和配置固定到 revision
`f6142f127a14b58dc602592e996cd7d8ff139351`。

采用以下公开参数：

| 参数 | 值 |
| --- | ---: |
| `vocab_size` | 154880 |
| `num_hidden_layers` | 78 |
| `num_attention_heads` | 64 |
| `num_key_value_heads` | 64 |
| `hidden_size` | 6144 |
| `kv_lora_rank` | 512 |
| `qk_rope_head_dim` | 64 |
| `v_head_dim` | 256 |
| `index_topk` | 2048 |
| `index_topk_freq` | 4 |
| `max_position_embeddings` | 1048576 |
| `dtype` | `bfloat16` |

单 token、单层压缩 KV 宽度定义为：

```text
kv_width = kv_lora_rank + qk_rope_head_dim
         = 512 + 64
         = 576
```

官方配置来源：

- <https://huggingface.co/zai-org/GLM-5.2/blob/f6142f127a14b58dc602592e996cd7d8ff139351/config.json>
- <https://github.com/zai-org/GLM-5>

## 4. 数据 preset

新增 `glm52-128k` preset：

| 参数 | 值 |
| --- | ---: |
| `seq_len` | 131072 |
| `topk` | 2048 |
| `decode_steps` | 4096 |
| `history_steps` | 10 |
| `first_query_position` | 126976 |
| `last_query_position` | 131071 |
| `buffer_size` | 8192 |
| `seed` | 20260717 |

正式 query positions 为闭区间 `[126976, 131071]`。用于第一轮正式 query 验证的
10 个 history query positions 为 `[126966, 126975]`。

任意一轮请求中的位置 `p` 必须满足：

```text
0 <= p < query_position
```

## 5. 真实文本来源

默认语料由以下 Project Gutenberg 公版英文剧本组成：

1. Oscar Wilde, *The Importance of Being Earnest*, eBook 844
2. George Bernard Shaw, *Pygmalion*, eBook 3825
3. William Shakespeare, *Hamlet*, eBook 1524
4. Henrik Ibsen, *A Doll's House*, eBook 2542

来源页面：

- <https://www.gutenberg.org/ebooks/844>
- <https://www.gutenberg.org/ebooks/3825>
- <https://www.gutenberg.org/ebooks/1524>
- <https://www.gutenberg.org/ebooks/2542>

下载器移除 Project Gutenberg 页头和页尾，解析角色名、台词和舞台说明。每部剧本是一个
独立 `conversation_id`，每条台词是一个递增的 `turn_id`。生成器按上面的固定 source/
conversation 顺序生成四个连续 corpus 块，绝不交错不同剧本的片段，也不循环重复来源。

已验证“按顺序填满 131072 token 后停止”的原规则会在前序剧本容量足够时漏掉后续来源，
与四来源 binding constraint 不兼容。实际规则因此改为确定性顺序 budget 分配：先对每个
source/conversation 的自然顺序片段进行 tokenizer 编码；处理每个 group 时，依据剩余 token
目标、剩余 group 数和后续 group 的实际 token 容量选择一个可行的均衡 budget，并只取该
group 的前缀。每个输入 group 至少贡献一个 token，容量不足的 group 会把未使用 budget
确定性转交给后续 group。若 `seq_len` 小于输入 group 数、任一 group 没有 token，或四个
来源总 token 数不足 `seq_len`，生成必须失败并报告原因。最后一个被选片段按 token 边界
截断；不会重复 segment 或补充合成文本。

每个规范化片段写成：

```text
SPEAKER: original dialogue text
```

舞台说明使用 `STAGE` 作为 speaker。原始文本不做同义改写或模型扩写。

下载完成后记录每个源文件的：

- eBook ID
- 标题
- 作者
- 下载 URL
- UTF-8 文件字节数
- SHA-256
- Project Gutenberg 许可说明

## 6. 官方 tokenizer

生成器使用：

```text
AutoTokenizer.from_pretrained(
    "zai-org/GLM-5.2",
    revision="f6142f127a14b58dc602592e996cd7d8ff139351",
    use_fast=True,
)
```

每个规范化对话片段单独调用官方 tokenizer，参数为：

```text
add_special_tokens=False
return_offsets_mapping=True
```

这样 token offset 不跨越片段边界。token ID、offset 和规范化文本在上述确定性 source/
conversation budget 内同步累积，并在每个来源块的前缀 token 边界截断。数据集保存 tokenizer
snapshot，因此服务器读取已生成数据时不需要联网。

正式生成阶段固定使用 `numpy==2.5.0` 与 `transformers==5.12.0`，
`constraints/glm52-artifact.txt` 和构建脚本共同 fail closed 检查完整版本；普通 CPU/NPU
数据回放不导入 `transformers`。

## 7. Token 与文本文件

### 7.1 `corpus.txt`

保存实际送入 tokenizer 的规范化片段拼接文本。文件只保留前 131072 个 token 覆盖到的
字符范围。

### 7.2 `text.jsonl`

每行对应一个片段：

```json
{
  "segment_id": 0,
  "source_id": "gutenberg-844",
  "source_title": "The Importance of Being Earnest",
  "author": "Oscar Wilde",
  "conversation_id": 0,
  "turn_id": 0,
  "speaker": "ALGERNON",
  "corpus_char_start": 0,
  "corpus_char_end": 96,
  "text": "ALGERNON: ..."
}
```

### 7.3 `tokens.npy`

- dtype：`uint32`
- shape：`[131072]`
- 内容：官方 GLM-5.2 token ID

### 7.4 `token_index.npy`

使用不含 Python object 的结构化 dtype：

| 字段 | dtype | 含义 |
| --- | --- | --- |
| `position` | `int32` | KV/token 位置 |
| `token_id` | `uint32` | GLM-5.2 token ID |
| `segment_id` | `int32` | `text.jsonl` 行号 |
| `char_start` | `int64` | `corpus.txt` 全局字符起点 |
| `char_end` | `int64` | `corpus.txt` 全局字符终点 |

speaker、来源和 turn 信息通过 `segment_id` 关联 `text.jsonl`，避免在每个 token 中重复
保存定长字符串。

`DatasetReader.token_record(position)` 返回：

- position
- token_id
- token 文本片段
- segment_id
- conversation_id
- turn_id
- speaker
- source_id
- source_title
- char_start
- char_end

## 8. 单层 BF16 KV 文件

### 8.1 文件布局

文件名为 `kv_cache.bf16`：

- 逻辑 dtype：`bfloat16`
- 物理 NumPy dtype：`uint16`
- shape：`[131072, 576]`
- row bytes：`576 * 2 = 1152`
- 文件大小：`131072 * 576 * 2 = 150994944` bytes，即 144 MiB

NumPy memmap 只负责承载 BF16 原始 16-bit 位模式。manifest 同时记录
`logical_dtype=bfloat16` 和 `storage_dtype=uint16`，禁止将原始位模式当作整数数值参与
计算。

### 8.2 数值生成

KV 数值是确定性的 mock 激活：

- 使用固定 seed 的 NumPy `PCG64`。
- 以固定 chunk size 1024 行依次生成。
- float32 临时值服从 `N(0, 0.25^2)`。
- 数值裁剪到 `[-2.0, 2.0]`。
- 使用 round-to-nearest-even 转为 BF16 原始位模式。
- 生成后检查所有解码值均为有限数。

生成器使用 NumPy 2.5.0；实际完整版本和固定 chunk size 写入 manifest。NumPy 完整版本、
seed、shape 和 chunk size 均相同时，必须生成逐字节一致的 KV 文件。

KV 数值仅用于验证真实字节宽度、mmap、DDR 读取和 BF16 NPU buffer 搬运；不能解释为
GLM-5.2 的真实激活分布。

## 9. Top-k 重叠定义

设正式 query `t` 的 top-k 集合为 `T_t`，每个集合包含 2048 个互不重复的位置。

最近 `k` 轮并集覆盖率定义为：

```text
R_k(t) = |T_t ∩ (T_(t-1) ∪ ... ∪ T_(t-k))| / |T_t|
```

分母始终是当前 top-k 大小 2048，不使用 Jaccard 相似度。

目标比例与整数计数为：

| k | 目标比例 | 目标计数 | 实际整数比例 |
| ---: | ---: | ---: | ---: |
| 1 | 35.0% | 717 | 35.0098% |
| 2 | 62.0% | 1270 | 62.0117% |
| 3 | 76.0% | 1556 | 75.9766% |
| 4 | 79.0% | 1618 | 79.0039% |
| 5 | 81.0% | 1659 | 81.0059% |
| 6 | 83.0% | 1700 | 83.0078% |
| 7 | 83.5% | 1710 | 83.4961% |
| 8 | 84.5% | 1731 | 84.5215% |
| 9 | 85.9% | 1759 | 85.8887% |
| 10 | 86.0% | 1761 | 85.9863% |

实现和验收以整数计数为准。

## 10. 最近使用年龄桶算法

### 10.1 每轮桶配额

累计计数的相邻差值定义当前 top-k 中每个最近使用年龄的数量：

| `reuse_age` | 数量 |
| ---: | ---: |
| 1 | 717 |
| 2 | 553 |
| 3 | 286 |
| 4 | 62 |
| 5 | 41 |
| 6 | 41 |
| 7 | 10 |
| 8 | 21 |
| 9 | 28 |
| 10 | 2 |
| 0，表示最近 10 轮未出现 | 287 |
| 合计 | 2048 |

一个位置的 `reuse_age=d` 表示它最近一次出现恰好位于 `t-d`，并且没有出现在
`t-d+1` 到 `t-1`。`reuse_age=0` 表示该位置从未出现，或最近一次出现早于 `t-10`。

### 10.2 状态

生成器维护：

- `last_seen[position]`：位置最近一次被选中的逻辑 step。
- 最近 10 轮的 top-k rows。
- 每个 position 的固定静态热度。
- position 到 `segment_id` 的映射。

每轮生成时，从历史 row `t-d` 中筛选仍满足 `last_seen=t-d` 的候选位置，不扫描全部
128K 位置。冷桶使用 `last_seen < t-10` 的因果有效位置。

### 10.3 桶内选择分数

每个候选位置使用以下确定性分数：

```text
selection_score =
    1.00 * static_salience
  + 1.50 * phase_bonus
  + 0.25 * recency_score
  + 0.01 * seeded_jitter
```

各分量定义为：

- `static_salience`：由 seed、position 和 token ID 的稳定哈希映射到截断指数分布
  `[0, 8]`，产生少量长期热点。
- `phase_bonus`：每 64 个正式 query 切换一个活跃对话片段；候选位置所属 segment
  越接近活跃 segment，分数越高。
- `recency_score`：`1 - log1p(query-position) / log1p(query)`，偏向较近上下文。
- `seeded_jitter`：由 seed、query step 和 position 的稳定哈希映射到 `[-1, 1]`，
  只用于打破同分。

每个桶选择分数最高的固定数量候选。合并所有桶后，再按同一
`selection_score` 从高到低排列 positions 和 scores。相同 seed 的输出顺序必须稳定。

### 10.4 Warm-up history

生成前 10 个 history rows 时，只强制已经存在的年龄桶，缺失的更老桶配额由冷桶补齐。
经过 10 轮后，各年龄桶候选容量达到正式配额。10 个 history rows 和对应 query
positions 写入数据集，但不交给 simulator 计入正式指标。

第一个正式 query 使用这 10 个 history rows 验证完整的 `R_1` 至 `R_10`。之后每个
正式 row 都以 history 加之前的正式 rows 为历史。

## 11. `requests.npz` schema

| key | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `positions` | `int32` | `[4096, 2048]` | 正式 top-k，按 score 降序 |
| `scores` | `float32` | `[4096, 2048]` | 合成 selection score |
| `reuse_age` | `int8` | `[4096, 2048]` | canonical dtype；1 至 10，0 表示冷桶 |
| `query_positions` | `int32` | `[4096]` | 126976 至 131071 |
| `history_positions` | `int32` | `[10, 2048]` | warm-up top-k |
| `history_query_positions` | `int32` | `[10]` | 126966 至 126975 |

旧数据集的 `weights` key 继续由 v1 reader 支持；新的 v2 数据集使用 `scores`，不重复
保存等价矩阵。

## 12. 重叠报告

`overlap_report.json` 至少包含：

- 稳定逻辑数据集路径 `dataset_path: "."`、schema version 和 `dataset_id`；实际 resolved
  path 仅由运行时 CLI 输出，不写入 canonical artifact。
- 正式 row 数量。
- 每个 `k=1..10` 的目标比例、目标计数、均值、最小值、最大值和最大绝对误差。
- 每个 `reuse_age` 的目标数量和观察数量。
- 失败 row 数量和前 20 个失败 row index。
- 当前 row 内重复位置数量。
- 因果违规数量。
- 越界位置数量。
- 正式 trace 的 unique position 数量。
- 各 row miss 数量的基础统计。
- BF16 finite/non-finite 精确计数。
- validator error sample 上限、是否截断和 omitted 精确计数；完整错误详情不得随坏 cell
  数量无界增长。

验收以集合交集重新计算结果为准，不能直接信任生成器写入的 `reuse_age`。

## 13. Manifest

`manifest.json` 使用 `schema_version=2`，包含：

- `dataset_id`：由 schema/generator algorithm version、source allocation/trace/KV
  完整生成参数（含 NumPy 完整版本）、四来源完整 metadata、官方 tokenizer identity，
  以及 corpus、segments、tokens、token index 和六个 trace arrays 的稳定逻辑摘要计算。
  raw KV 文件 hash 不进入 ID。
- preset 全部字段。
- GLM-5.2 profile 全部字段。
- tokenizer 名称、revision、snapshot 相对路径。
- 文本来源、SHA-256 和许可信息。
- tokenization policy。
- 规范化 `generation` 参数和逐项 `content_digests`；overlap report 保存相同副本。
- KV logical/storage dtype、shape、row bytes、文件 bytes、生成分布和 seed。
- top-k overlap 目标比例、整数计数和年龄桶配额。
- 除 manifest 自身外，每个输出文件的相对路径、shape、dtype、字节数和 SHA-256。
- overlap report 总结。

DatasetReader 根据 `schema_version` 选择 v1 或 v2 校验逻辑。v2 reader 从已加载的
持久化内容重算逻辑摘要和 dataset ID；v1 不要求 hash closure，但所有 file roles 仍执行
lexical containment 和全 component symlink/junction 防护。

## 14. CLI 与一键构建

新增：

```bash
python -m pip install -c constraints/glm52-artifact.txt -e ".[dev,glm52]"
OFFLINE=1 FORCE=1 PYTHON=.venv/bin/python \
  bash scripts/build_glm52_overlap_dataset.sh
```

默认输出：

```text
data/sources/glm52-dialogue/
datasets/glm52-128k-overlap/
```

脚本依次执行：

1. 检查 Python 3.12、NumPy 2.5.0 和 Transformers 5.12.0。
2. 在线模式下载并校验四部剧本；`OFFLINE=1` 仅验证并复用现有四来源。
3. 从固定 revision 加载 tokenizer；离线模式强制 `HF_HUB_OFFLINE=1`。
4. 生成 token、metadata 和 corpus。
5. 分块生成 BF16 KV memmap。
6. 生成 history 和 4096 个正式 top-k rows。
7. 运行完整验证器。

同时新增独立验证命令：

```bash
python scripts/validate_dataset.py \
  --dataset datasets/glm52-128k-overlap
```

现有 `run_simulation.py` 无需改变调用形式：

```bash
python scripts/run_simulation.py \
  --dataset datasets/glm52-128k-overlap \
  --policy lru \
  --buffer-size 8192 \
  --backend cpu
```

Ascend 910C：

```bash
bash scripts/run_910c_smoke.sh
```

正式 smoke 默认 dataset 为 `datasets/glm52-128k-overlap`、buffer 为 8192。它在 probe 和
NPU replay 前运行独立 validator；缺少正式文件时失败且不生成 tiny fallback。probe 将
返回 tensor reinterpret 为 raw BF16 bits，与已知 source rows 逐值比较。

## 15. BF16 backend

CPU reader 将 `kv_cache.bf16` mmap 为 `np.uint16`，保持原始 BF16 位模式。

CPU backend 的 slot buffer 使用同样的 `uint16`，用于验证行复制和 slot 映射；需要数值
检查时由独立辅助函数将 BF16 转为 float32。

`torch_npu` backend：

1. 在 NPU 上分配 `[buffer_size, 576]`、dtype 为 `torch.bfloat16` 的 `kv_slots`。
2. miss 时从 mmap 读取一行 `uint16`。
3. 通过 PyTorch dtype reinterpret 将该行解释为 `torch.bfloat16`。
4. 将 BF16 row 复制到目标 NPU slot。
5. 返回位于 NPU 上的 `slot_indices` 和对应 `topk_kv`。

命中查询和替换策略 metadata 继续位于 CPU；NPU 发起请求和 NPU buffer 语义保持不变。

## 16. 错误处理

以下情况必须失败并返回非零状态：

- Python 不是 3.12。
- tokenizer revision 下载或加载失败。
- tokenizer 不是 fast tokenizer，无法返回 offset mapping。
- 任一文本下载失败或正文解析为空。
- 四部剧本文本不足 131072 个 token。
- 输出目录非空且未显式指定 `--force`。
- 年龄桶候选数不足目标配额。
- top-k row 包含重复、越界或未来位置。
- 任一正式 row 的重叠整数计数不等于目标。
- KV 文件大小、shape、dtype 或有限值检查失败。
- manifest 中任一 SHA-256 与实际文件不一致。

生成先写入同级临时目录。只有完整验证成功后才原子重命名为最终目录。`--force` 只允许
替换目标数据集目录，不删除源文本和其他数据集。

## 17. 测试策略

### 17.1 单元测试

- GLM-5.2 profile 精确匹配官方参数。
- 累计比例正确转换为整数计数和年龄桶差值。
- 小 top-k 配置下年龄桶生成器逐 row 满足覆盖率。
- warm-up 后第一轮正式 query 满足全部 10 个窗口。
- top-k 无重复、无越界、无因果违规。
- 相同 seed 输出一致，不同 seed 保持配额但位置不同。
- score 顺序为非递增。
- token offset 能重建 token 文本。
- BF16 round-to-nearest-even 转换和 float32 回读正确。
- v1 DatasetReader 继续读取旧数据。
- v2 DatasetReader 校验新增 schema。
- CPU backend 能复制 raw BF16 row。
- torch/torch_npu 不存在时仍保持 guarded import。

测试中的 tokenizer 使用测试目录内的小型 fast tokenizer fixture，不访问网络。

### 17.2 集成测试

- 使用缩小的 `glm52-test` preset 生成完整 v2 数据集。
- CLI 下载器使用本地 HTTP fixture 或注入 downloader，不访问公共网络。
- `generate -> validate -> inspect -> cpu simulate` 全流程通过。
- 故意修改 positions、query position、KV 尾部字节和 manifest hash 时验证器必须失败。

### 17.3 最终数据验收

生成最终 128K 数据后运行完整验证器，验收条件：

- `positions.shape == (4096, 2048)`
- `kv_cache.bf16` 大小为 150994944 bytes
- 4096 个正式 rows 的 10 组重叠计数全部通过
- duplicate、causal violation、out-of-range 均为 0
- CPU simulator 完成一次 LRU 回放
- 完整 pytest 通过
- deterministic archive 的 Python inventory 不含 AppleDouble、link 或 path traversal，
  并在 fresh extraction 中通过完整 pytest 与 validator

910C BF16 smoke 由服务器脚本执行，不作为本地 pytest 的通过条件。

## 18. 兼容性与迁移

- 保留 `deepseek_v3_mla_profile()` 和现有 `tiny/full` preset。
- v1 数据集继续使用 `kv_cache.dat` float16 和 `weights`。
- v2 GLM-5.2 数据集使用 `kv_cache.bf16` uint16 storage 和 `scores`。
- simulator 和 replacement policy 继续只依赖 `positions`，但 batch pinning 要求策略
  `evict` 入口迁移为
  `evict(residents, step, *, eligible_candidates=None)`：`residents` 是完整驻留集，
  `eligible_candidates` 是本轮可淘汰子集。
- backend 根据 manifest dtype 选择 float16 或 bfloat16 slot。
- 内置策略继续兼容直接 `evict(residents, step)`；接入 CPU/NPU backend 的自定义策略必须
  接受 `eligible_candidates` keyword-only 参数，不通过捕获 `TypeError` 回退旧签名。
- 策略可选实现 `begin_batch(residents, eligible_candidates, *, step)` 与 `end_batch()`；
  backend 每批各调用一次，期间复用同一可变候选集合，使 LFU/Random 等策略只构建一次
  批次候选索引。未实现可选 hook 不改变正确性。

## 19. 交付物

实现完成后交付：

- GLM-5.2 profile 和 preset。
- 官方 tokenizer adapter。
- 多剧本下载与解析。
- BF16 memmap 生成和读取。
- 年龄桶 top-k 生成器。
- overlap 验证器和报告。
- v2 DatasetReader。
- CPU 与 torch_npu BF16 backend。
- 一键构建和 910C smoke 脚本。
- portable patch apply helper、确定性 release packaging script 和成员 inventory。
- 中文 README 使用说明。
- 自动化测试。
- 生成好的 `datasets/glm52-128k-overlap` 数据集。
- 面向服务器拷贝的压缩包和文件清单。
