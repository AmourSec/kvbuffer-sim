# NPU KV Buffer Backend 设计

## 目标

为现有 KV cache offload 测试框架新增一个可选的 `torch_npu` backend，让固定大小 KV buffer 的实际 KV 数据驻留在华为 Ascend 910C 的 NPU 显存中。每轮输入由 NPU 侧产生的 top-k token position 表示；处理结束时，本轮 top-k 对应的 KV 全部在 NPU buffer 中，并返回 NPU 上的 `slot_indices`，供后续通过 gather 获取 KV。

## 非目标

第一阶段不实现 NPU 侧 hash table，不返回底层 device pointer，也不写 Ascend 自定义算子。命中查询、替换策略和 slot metadata 允许放在 CPU 上执行。

## 数据流

一轮请求流程：

1. 调用方提供 top-k positions，推荐在 NPU 上以 tensor 表示；CLI 的 `torch_npu` backend 会先通过 `prepare_positions()` 把每轮 CPU trace row 转成 NPU tensor。
2. backend 将 NPU positions 同步为 CPU list，用 CPU metadata 查询命中：
   - `position_to_slot: dict[int, int]`
   - `slot_to_position: list[int | None]`
   - `free_slots: list[int]`
3. 对命中 position，直接返回已有 slot。
4. 对未命中 position：
   - 如果还有空 slot，使用空 slot。
   - 如果 buffer 已满，调用替换策略选 victim position。
   - 从 DDR/mmap `kv_cache.dat` 读取对应 KV row。
   - 将 KV row 拷贝到 NPU `kv_slots[slot]`。
   - 更新 CPU metadata 和替换策略状态。
5. 返回 `BatchResult`，其中 `slot_indices` 位于 NPU device，`kv_slots` 是 NPU 上的完整 buffer tensor。

处理完成后必须满足：本轮所有 top-k position 都能在 `position_to_slot` 中找到，且 `kv_slots[slot_indices]` 可得到 top-k KV tensor。

## 架构

新增 `kvbuffer.backends` 包：

- `base.py`：定义 `BatchResult` 和 backend 协议。
- `cpu.py`：纯 NumPy backend，用于本地测试和验证 slot 语义。
- `torch_npu.py`：可选 torch/torch_npu backend。模块可导入，但实际初始化时才要求安装 `torch` 和 `torch_npu`。

现有 `simulate_trace()` 保持 CPU 统计路径不变。新增 `simulate_trace_with_backend()` 用 backend 实际执行每轮 top-k ensure 流程，并复用原有 metric 输出。

## 错误处理

- `torch_npu` 不可用时，初始化 `TorchNpuKvBuffer` 抛出清晰 `RuntimeError`。
- positions 必须是一维 top-k 输入；二维 trace 由 simulator 逐行调用 backend。
- position 越界由 backend 抛出 `IndexError`。
- `buffer_size` 必须为正。

## 测试

本机验证范围：

- CPU backend 能在 miss 时加载 KV，返回 slot indices，并保持 `kv_slots[slot]` 与 mmap KV row 一致。
- CPU backend 能处理 eviction，旧 position 被移除，新 position 占据 slot。
- `simulate_trace_with_backend()` 统计命中、miss、eviction。
- `torch_npu` backend 在未安装 runtime 时给出明确错误，不影响普通测试。
- CLI 支持 `--backend cpu|torch_npu` 和 `--device`。

910C 服务器验证范围：

- `python -c "import torch, torch_npu; print(torch.npu.is_available())"` 返回可用。
- `run_simulation.py --backend torch_npu --device npu:0` 能返回 metrics。
- 处理结束时返回的 `slot_indices` 在 `npu:0` 上，`kv_slots[slot_indices]` 可执行。
