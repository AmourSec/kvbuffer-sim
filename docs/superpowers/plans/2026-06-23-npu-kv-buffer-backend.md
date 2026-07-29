# NPU KV Buffer Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a backend layer that can keep KV buffer rows on NPU through torch_npu while preserving a CPU fallback for local tests.

**Architecture:** Keep the existing CPU-only metrics simulator unchanged for compatibility. Add focused backend classes for actual slot management and data movement, then add a second simulator entry point that drives a backend row by row and returns the same metrics shape. The torch_npu backend keeps KV rows on `npu:0` but uses CPU metadata for hit lookup and replacement policy.

**Tech Stack:** Python 3.12, NumPy, optional PyTorch + torch_npu on Ascend 910C, pytest.

---

### Task 1: Backend Tests

**Files:**
- Create: `tests/test_backends.py`

- [ ] **Step 1: Write failing CPU backend tests**

Add tests covering `CpuKvBuffer.ensure_on_device()`, eviction, and returned slot indices.

- [ ] **Step 2: Write failing torch_npu guard test**

Patch import loading so `TorchNpuKvBuffer` initialization reports that torch/torch_npu is unavailable.

- [ ] **Step 3: Run tests to verify RED**

Run: `.venv/bin/python -m pytest tests/test_backends.py -q`

Expected: imports fail because `kvbuffer.backends` does not exist yet.

### Task 2: Backend Implementation

**Files:**
- Create: `src/kvbuffer/backends/__init__.py`
- Create: `src/kvbuffer/backends/base.py`
- Create: `src/kvbuffer/backends/cpu.py`
- Create: `src/kvbuffer/backends/torch_npu.py`

- [ ] **Step 1: Implement shared result type and protocol**

Define a `BatchResult` dataclass and protocol accepted by the simulator.

- [ ] **Step 2: Implement CPU backend**

Use NumPy arrays for `kv_slots` and Python dict/list metadata for slot lookup.

- [ ] **Step 3: Implement torch_npu backend**

Use guarded imports and allocate `kv_slots` on the configured NPU device.

- [ ] **Step 4: Run backend tests**

Run: `.venv/bin/python -m pytest tests/test_backends.py -q`

Expected: backend tests pass.

### Task 3: Simulator and CLI Integration

**Files:**
- Modify: `src/kvbuffer/simulator.py`
- Modify: `scripts/run_simulation.py`
- Modify: `tests/test_simulator.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Add failing simulator/CLI tests**

Cover backend-driven metrics and `--backend cpu`.

- [ ] **Step 2: Add `simulate_trace_with_backend()`**

Iterate trace rows, call backend, and summarize metrics with real backend counters.

- [ ] **Step 3: Add CLI options**

Add `--backend cpu|torch_npu` and `--device`, preserving the old default path.

- [ ] **Step 4: Run targeted tests**

Run: `.venv/bin/python -m pytest tests/test_backends.py tests/test_simulator.py tests/test_cli.py -q`

Expected: targeted tests pass.

### Task 4: Documentation and Verification

**Files:**
- Modify: `README.md`
- Regenerate: `kvbuffer_changes.patch`

- [ ] **Step 1: Document NPU backend usage**

Add Chinese instructions for 910C server setup and `--backend torch_npu`.

- [ ] **Step 2: Run full tests**

Run: `.venv/bin/python -m pytest -q`

Expected: all tests pass.

- [ ] **Step 3: Regenerate patch**

Update `kvbuffer_changes.patch` so it includes the NPU backend changes and excludes generated data, venv, caches, and egg-info.
