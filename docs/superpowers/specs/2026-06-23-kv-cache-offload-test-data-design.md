# KV Cache Offload Test Data Design

## Goal

Build a Python 3.12 + NumPy test-data and simulation framework for evaluating KV cache offload algorithms where the full cache lives in DDR and a fixed-size NPU-side buffer keeps a hot subset of token KV entries.

The first deliverable is a local, reproducible data generator and simulator, not a production NPU runtime. It should generate long-context dialogue-like token streams around 128K tokens, top-k access traces around 2K entries per decode step, token metadata, mmap-backed mock KV data, and metrics that make replacement-policy experiments easy to run and compare.

## Context And Constraints

- The workspace is currently empty and is not a git repository.
- The implementation must use an isolated `.venv` environment.
- The required Python version is Python 3.12.
- The code must be portable to a Linux server with NPU hardware later.
- The first implementation must avoid macOS-specific APIs and avoid NPU-specific runtime dependencies.
- Network access must not be required for normal dataset generation, tests, or simulation.
- Public DeepSeek-V4 implementation parameters are not assumed stable. The default model profile will use a configurable DeepSeek-V3-like MLA profile based on the public DeepSeek-V3 config fields, including `n_layers=61`, `n_heads=128`, `kv_lora_rank=512`, `v_head_dim=128`, and `vocab_size=129280`.
- DeepSeek-V3 official config reference: https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3/main/inference/configs/config_671B.json

## Design Approach

Use a reproducible synthetic dialogue dataset with realistic long-context structure, plus an import path for real dialogue JSONL later.

The generated text does not need to be semantically perfect. It must create token distributions and reuse patterns useful for KV-buffer experiments: repeated entities, long system prompts, multi-turn user/assistant exchanges, code blocks, tool-call-like spans, summaries, delayed references to earlier content, and mixed English/Chinese content. These patterns create more meaningful access locality than pure random token streams.

KV data will be mock data, not full DeepSeek-scale tensors. The framework will write a deterministic NumPy memmap file that can be indexed by token position and interpreted as compressed MLA-style KV blocks. This keeps the data small enough for daily algorithm iteration while preserving the read/write behavior needed for buffer simulation.

## Data Outputs

A generated dataset lives under `datasets/<dataset_name>/`.

Required files:

- `manifest.json`: dataset parameters, model profile, dtype, shapes, seed, token count, top-k size, and file paths.
- `text.jsonl`: source dialogue segments with `conversation_id`, `turn_id`, `role`, and `text`.
- `tokens.npy`: `uint32` token ids of shape `[seq_len]`.
- `token_index.npy`: structured NumPy array mapping every token position to text segment metadata.
- `kv_cache.dat`: mmap-backed mock KV blocks.
- `requests.npz`: decode request trace containing per-step top-k token positions and optional weights.

The default full dataset should target:

- `seq_len = 131072`
- `topk = 2048`
- `decode_steps = configurable`, default `512`
- `buffer_size = configurable`, default `8192`

The test dataset should be small:

- `seq_len = 4096`
- `topk = 128`
- `decode_steps = 64`
- `buffer_size = 512`

## Tokenization

The default tokenizer will be deterministic and local:

- It will split text into UTF-8 aware pieces suitable for English, Chinese, punctuation, whitespace, and code-like tokens.
- It will map token pieces to stable `uint32` ids using a seeded/stable hashing scheme bounded by the configured `vocab_size`.
- It will expose decode/debug helpers for inspection, but exact reconstruction of all whitespace is not a hard requirement for the first version.

This avoids depending on Hugging Face downloads in the normal workflow. A future optional tokenizer adapter can be added without changing the dataset reader API.

## Mock KV Format

The default mock KV profile is MLA-like:

- Store per-token latent KV data as `float16`.
- Default per-token vector width: `kv_lora_rank + qk_rope_head_dim`, initially `512 + 64 = 576`.
- Shape: `[seq_len, kv_width]`.
- File: `kv_cache.dat`, opened via `np.memmap`.

The generator must produce deterministic values from token position, token id, and seed. Re-running with the same manifest settings must reproduce identical data.

The framework must keep model shape settings configurable so later experiments can switch to a larger or smaller KV representation without changing simulator logic.

## Access Trace

The generator will create `requests.npz` with:

- `positions`: `int32` array of shape `[decode_steps, topk]`.
- `weights`: `float32` array of shape `[decode_steps, topk]`.
- `query_positions`: `int32` array of shape `[decode_steps]`.

The trace should combine several locality patterns:

- Recent-window attention.
- Repeated references to earlier dialogue turns.
- Periodic retrieval from system prompt and summaries.
- Bursts around code/tool-call spans.
- Random low-weight background accesses.

The simulator consumes these traces directly. It does not need model logits or attention computation.

## Python Package Layout

Create a package named `kvbuffer`.

Planned modules:

- `kvbuffer/config.py`: dataclasses for dataset, model profile, generator, and simulator settings.
- `kvbuffer/tokenizer.py`: local deterministic tokenizer and token-id mapping.
- `kvbuffer/dialogue.py`: synthetic long-dialogue text generator.
- `kvbuffer/dataset.py`: dataset writer and reader APIs.
- `kvbuffer/kv.py`: mmap KV creation and read helpers.
- `kvbuffer/trace.py`: top-k access trace generation.
- `kvbuffer/policies.py`: buffer replacement policies.
- `kvbuffer/simulator.py`: NPU-buffer simulation loop.
- `kvbuffer/metrics.py`: metric aggregation.

Planned scripts:

- `scripts/generate_dataset.py`: generate test or full datasets.
- `scripts/run_simulation.py`: run a policy over a dataset and print metrics.
- `scripts/inspect_token.py`: inspect token id, text metadata, and KV shape for a position.

## Simulator Behavior

The simulator models a fixed-size NPU buffer containing token positions. For each decode step:

1. Read the step's top-k requested positions.
2. Check whether each position is already in the NPU buffer.
3. Count hits and misses.
4. For misses, simulate a DDR load from the mmap KV file.
5. If the buffer is full, evict entries according to the selected policy.
6. Update policy state and metrics.

Initial policies:

- `lru`: least recently used.
- `lfu`: least frequently used with LRU tie-break.
- `fifo`: oldest loaded entry.
- `random`: seeded random eviction.
- `oracle_next_use`: offline baseline using future trace knowledge.

## Metrics

The framework must report:

- Total requests.
- Hits.
- Misses.
- Hit rate.
- DDR loads.
- Evictions.
- Unique positions requested.
- Estimated bytes loaded from DDR.
- Mean misses per step.
- P50/P95/P99 misses per step.
- Optional latency proxy using configurable cost per hit, DDR load, and eviction.

Metrics should be returned as a Python dict and printable as compact JSON.

## Testing Strategy

Use `pytest` inside the Python 3.12 `.venv`.

Test coverage must include:

- Tokenizer determinism for repeated input.
- Dataset generation creates all manifest-declared files.
- Dataset reader returns token id and metadata for known positions.
- KV memmap reads are deterministic and have expected shape/dtype.
- Trace generation respects `[decode_steps, topk]` shape and valid position range.
- LRU, LFU, FIFO, random, and oracle policies produce expected behavior on small hand-written traces.
- Simulator metrics match hand-computed hit/miss counts on a small trace.

## Environment Workflow

Create and use a project-local virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

The package should be declared with `pyproject.toml`. Required runtime dependencies should be minimal:

- `numpy`

Development dependencies:

- `pytest`

No dependency should require GPU, NPU, CUDA, ROCm, or macOS-specific runtime support.

## Command-Line UX

Generate a quick test dataset:

```bash
python scripts/generate_dataset.py --preset tiny --output datasets/tiny
```

Generate the default 128K-token dataset:

```bash
python scripts/generate_dataset.py --preset full --output datasets/full_128k
```

Inspect a token:

```bash
python scripts/inspect_token.py --dataset datasets/full_128k --position 12345
```

Run simulation:

```bash
python scripts/run_simulation.py --dataset datasets/full_128k --policy lru --buffer-size 8192
```

Expected simulation output is JSON suitable for saving into experiment logs.

## Error Handling

The reader should fail fast with clear exceptions when:

- `manifest.json` is missing.
- Required files are missing.
- File shapes do not match manifest settings.
- Requested token positions are outside `[0, seq_len)`.
- `topk` or `buffer_size` is invalid.

Scripts should return non-zero exit codes on invalid input and print concise error messages.

## Out Of Scope For First Version

- Real NPU runtime integration.
- Real DeepSeek model inference.
- Full DeepSeek-scale KV tensors.
- Online dataset downloads.
- Hugging Face tokenizer download as a required path.
- Distributed execution.
- Binary compatibility with a C++ reader.

The design keeps these as future extensions by making data formats explicit and keeping runtime code independent of the data generator.

## Open Decisions Resolved

- Use Python + NumPy first.
- Use a standalone `.venv`.
- Require Python 3.12.
- Generate portable files for later Linux/NPU use.
- Default to DeepSeek-V3-like configurable parameters because stable DeepSeek-V4 implementation parameters are not available in the current workspace.
