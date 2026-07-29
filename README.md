# kvbuffer

`kvbuffer` 是一套基于 Python 3.12 + NumPy 的 KV cache 卸载实验工具，用于生成长上下文测试数据，并模拟固定大小 NPU buffer 的替换策略。

它面向这样的场景：完整 KV cache 放在 DDR 中，NPU 显存只保留一段固定长度 buffer；推理访问 KV 时先查 NPU buffer，未命中则从 DDR 加载，buffer 满时按策略淘汰旧 KV。

## 环境准备

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

## 快速开始

```bash
python scripts/generate_dataset.py --preset tiny --output datasets/tiny
python scripts/inspect_token.py --dataset datasets/tiny --position 12
python scripts/run_simulation.py --dataset datasets/tiny --policy lru --buffer-size 512
python scripts/run_simulation.py --dataset datasets/tiny --policy lru --buffer-size 512 --backend cpu
```

生成的数据集使用 JSON、NumPy `.npy` / `.npz` 和 NumPy memmap 文件，能在 macOS 和 Linux 之间迁移。数据生成和模拟阶段不依赖 NPU runtime。

## 生成完整 128K 数据集

```bash
python scripts/generate_dataset.py --preset full --output datasets/full_128k
python scripts/run_simulation.py --dataset datasets/full_128k --policy lru --buffer-size 8192
python scripts/run_simulation.py --dataset datasets/full_128k --policy oracle_next_use --buffer-size 8192
```

默认 `full` preset 使用：

- `seq_len = 131072`
- `topk = 2048`
- `decode_steps = 512`
- `buffer_size = 8192`
- `kv_width = 576`

生成的 mock KV 文件约 144 MiB。

## GLM-5.2 真实文本 128K 重叠数据集

以下流程生成正式的 `datasets/glm52-128k-overlap` 数据集。它使用四个固定的
Project Gutenberg 英文剧本，每个来源只使用一次，并使用官方
`zai-org/GLM-5.2@f6142f127a14b58dc602592e996cd7d8ff139351` tokenizer；不会使用
fake tokenizer、`LocalTokenizer` 或合成文本替代它们。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -c constraints/glm52-artifact.txt -e ".[dev,glm52]"
OFFLINE=1 FORCE=1 PYTHON=.venv/bin/python \
  bash scripts/build_glm52_overlap_dataset.sh
python scripts/validate_dataset.py --dataset datasets/glm52-128k-overlap
python scripts/run_simulation.py \
  --dataset datasets/glm52-128k-overlap \
  --policy lru \
  --buffer-size 8192 \
  --backend cpu
```

正式数据集的 token ID 和对应文本均来自上述真实语料及官方 tokenizer。KV 和 decode
top-k trace 则是为了固定形状、因果性和指定 overlap 目标而生成的**约束合成数据**；它们
不是由 GLM-5.2 模型前向计算得到的真实激活或注意力分数。数据形状固定为
`seq_len=131072`、单层 `kv_width=576` 的 raw BF16（以 `uint16` 位模式存储）KV，以及
`4096 x 2048` 的 top-k 请求 trace。单层 KV 文件为 150,994,944 bytes；按 GLM-5.2 的
78 层线性外推，完整 KV 理论容量约为 10.97 GiB。

GitHub 仓库中不会直接提交 `kv_cache.bf16`，因为它超过 GitHub 普通 git 单文件
100MB 限制。仓库保存的是 `datasets/glm52-128k-overlap/kv_cache.bf16.parts/`
下的分片。clone 后可手动恢复：

```bash
python scripts/materialize_kv_cache.py --dataset datasets/glm52-128k-overlap
```

`scripts/run_910c_smoke.sh` 会在正式校验前自动执行同样的恢复逻辑；若已存在
`kv_cache.bf16` 且 SHA-256 与 `manifest.json` 一致，则直接跳过。

overlap 报告的分母始终是**当前窗口的 top-k（2048）**，即计算当前窗口中复用项所占比例，
不是 Jaccard 相似度。`torch_npu` 910C backend 的 KV slots 位于 NPU，但命中判断、替换策略
和其它 metadata 仍位于 CPU；本地 CPU 验证不等价于 910C runtime smoke。

正式构建环境由 `constraints/glm52-artifact.txt` 固定为 `numpy==2.5.0` 和
`transformers==5.12.0`，构建脚本会 fail closed 检查完整版本。`OFFLINE=1` 会设置
`HF_HUB_OFFLINE=1`、复用现有四来源和缓存中的固定 tokenizer，不调用 downloader；
`FORCE=1` 只允许替换正式 dataset 目录，不覆盖来源目录。

schema v2 的 `dataset_id` 绑定 schema/generator algorithm version、完整生成参数、四来源
metadata、官方 tokenizer identity，以及 corpus、segments、tokens、token index 和全部
trace arrays 的稳定逻辑摘要。reader 会从实际加载的持久化内容重算这些摘要与 ID。

可检查末尾 token 的真实归属与 KV 表示：

```bash
python scripts/inspect_token.py \
  --dataset datasets/glm52-128k-overlap \
  --position 126976
```

## 使用真实文本生成数据集

默认合成文本适合功能测试，但不适合评估自然语言上下文。推荐用公版小说或对话密集剧本作为 `--source-text`。

一键下载 Oscar Wilde 的公版剧本《The Importance of Being Earnest》并生成 128K 数据集：

```bash
bash scripts/build_public_text_dataset.sh
```

等价的手动命令：

```bash
python scripts/download_public_text.py --source earnest --output data/sources/earnest.txt
python scripts/generate_dataset.py \
  --preset full \
  --output datasets/full_earnest \
  --source-text data/sources/earnest.txt \
  --source-kind play
```

也可以用 Jane Austen 的公版小说《Pride and Prejudice》：

```bash
SOURCE_ID=pride PRESET=full OUTPUT=datasets/full_pride bash scripts/build_public_text_dataset.sh
```

可查看内置公版来源：

```bash
python scripts/download_public_text.py --list
```

如果你已经有自己的真实对话或小说文本，直接传本地 UTF-8 文件：

```bash
python scripts/generate_dataset.py \
  --preset full \
  --output datasets/full_real_text \
  --source-text /path/to/real_text.txt \
  --source-kind auto
```

## 输出文件

每个数据集目录包含：

- `manifest.json`：数据集参数、模型 profile、文件路径和 shape 信息。
- `text.jsonl`：合成多轮对话文本。
- `tokens.npy`：`uint32` token id 序列。
- `token_index.npy`：每个 token 对应的 turn、role、字符 offset 等元数据。
- `kv_cache.dat`：`float16` NumPy memmap mock KV 数据。
- `requests.npz`：decode 阶段的 top-k 访问 trace。

## 支持的替换策略

```bash
python scripts/run_simulation.py --dataset datasets/full_128k --policy lru --buffer-size 8192
python scripts/run_simulation.py --dataset datasets/full_128k --policy lfu --buffer-size 8192
python scripts/run_simulation.py --dataset datasets/full_128k --policy fifo --buffer-size 8192
python scripts/run_simulation.py --dataset datasets/full_128k --policy random --buffer-size 8192
python scripts/run_simulation.py --dataset datasets/full_128k --policy oracle_next_use --buffer-size 8192
```

模拟输出是 JSON，包含 hit rate、misses、DDR load bytes、evictions、每步 miss 分布和 latency proxy 等指标。

### 自定义策略

自定义 replacement policy 需要实现 `on_load(position, step)`、
`on_access(position, step, hit)` 和
`evict(residents, step, *, eligible_candidates=None)`；若策略维护驻留 metadata，还应实现
`on_evict(position, step)` 以便 backend 在真实淘汰后清理状态。backend 调用 `evict` 时，
`residents` 始终是完整驻留集，`eligible_candidates` 是本轮未被请求、允许淘汰的驻留子集；
返回值必须同时属于两者。内置策略仍支持直接调用 `policy.evict(residents, step)`，但接入
CPU/NPU backend 的自定义策略必须接受 `eligible_candidates` 这个 keyword-only 参数。
backend 不会捕获 `TypeError` 后退回旧签名。

需要为同一批次预建候选索引的策略还可实现
`begin_batch(residents, eligible_candidates, *, step)` 和 `end_batch()`；backend 每批各调用
一次，并在两者之间复用同一个可变 `eligible_candidates` 集合。未实现这两个可选 hook 的
策略仍按上述 `evict` 契约正确运行。

## Backend 模式

`run_simulation.py` 支持三种 backend：

- `--backend metrics`：默认模式，只做原有 CPU hit/miss 统计，不真实加载 KV row，速度最快。
- `--backend cpu`：用 NumPy 在 CPU 上维护真实 `kv_slots`，每轮 top-k 都会返回 slot indices，适合本地验证真实 slot 语义。
- `--backend torch_npu`：用 `torch_npu` 在 NPU 上分配真实 `kv_slots`，miss 时从 DDR/mmap 读取 KV row 并拷贝到 NPU buffer。

CPU backend 示例：

```bash
python scripts/run_simulation.py \
  --dataset datasets/full_128k \
  --policy lru \
  --buffer-size 8192 \
  --backend cpu
```

`torch_npu` backend 的第一阶段边界是：KV buffer 数据在 NPU 上，命中查询和替换策略 metadata 在 CPU 上。CLI 会先把每轮 top-k positions 转成 NPU tensor，再由 backend 同步到 CPU metadata 做命中查询。每轮 top-k 处理结束后，backend 返回 NPU 上的 `slot_indices`，可通过 `kv_slots[slot_indices]` 取到本轮 top-k KV。

## 华为 Ascend 910C 运行

在 910C 服务器上安装匹配版本的 PyTorch、CANN 和 `torch_npu` 后，先验证 runtime：

```bash
python -c "import torch, torch_npu; print(torch.npu.is_available())"
```

然后运行：

```bash
python scripts/run_simulation.py \
  --dataset datasets/glm52-128k-overlap \
  --policy lru \
  --buffer-size 8192 \
  --backend torch_npu \
  --device npu:0
```

正式 gate 使用一键 smoke 脚本。它默认验证
`datasets/glm52-128k-overlap`、buffer 8192；若只存在 KV 分片，会先恢复
`kv_cache.bf16`，再运行独立 validator，再以已知 raw BF16
行检查 `torch_npu` 返回值，最后回放正式数据。缺少 manifest 或任一正式文件会立即失败，
不会生成 tiny fallback：

```bash
bash scripts/run_910c_smoke.sh
```

可用环境变量覆盖默认参数：

```bash
DATASET=datasets/glm52-128k-overlap DEVICE=npu:0 BUFFER_SIZE=8192 POLICY=lru bash scripts/run_910c_smoke.sh
```

上述正式命令使用 bundle 内的单层 BF16 `datasets/glm52-128k-overlap`。本机没有 910C 或
`torch_npu` runtime，因此没有在本机验证这条 BF16 NPU 路径；它只能在匹配 PyTorch、CANN
和 `torch_npu` 的服务器上执行。这一版返回的是 slot indices，不返回底层 device pointer。
如果后续要让自定义 Ascend kernel 直接消费地址，需要继续增加 C++/Ascend runtime 或自定义算子接口。

## 发布包与 patch

完整 patch 应通过 portable helper 应用；helper 在真实 apply 后恢复新增 shell entrypoint
的 executable mode：

```bash
.venv/bin/python scripts/apply_glm52_patch.py \
  --patch kvbuffer_glm52_changes.patch \
  --target /path/to/fresh-baseline
```

release archive 只能由确定性 packaging script 生成。脚本使用显式 payload allowlist 和固定
tar/gzip metadata，并生成成员 inventory：

```bash
.venv/bin/python scripts/package_glm52_release.py package \
  --root . \
  --output kvbuffer_glm52_910c_bundle.tar.gz
```

发布前必须在全新目录用 Python portable 视图检查、解压，并运行完整 pytest 与正式
validator：

```bash
.venv/bin/python scripts/package_glm52_release.py verify \
  --archive kvbuffer_glm52_910c_bundle.tar.gz \
  --inventory kvbuffer_glm52_910c_bundle.inventory.json \
  --extract-dir /tmp/kvbuffer-glm52-release-check \
  --python .venv/bin/python
```

archive 不允许 AppleDouble `._*`、xattr sidecar、symlink、hardlink 或 path traversal。

## 迁移到 Linux/NPU 服务器

把仓库和生成好的 `datasets/` 目录拷贝到 Linux 服务器后，重新创建 Python 3.12 `.venv`，再运行同样的 CLI 命令即可。

默认 `metrics` 和 `cpu` backend 不会导入任何 NPU runtime 库。只有使用 `--backend torch_npu` 时才需要服务器安装 `torch_npu`。
