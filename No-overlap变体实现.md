# No-overlap变体实现

<cite>
**本文引用的文件**
- [benchmark.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu)
- [benchmark_k8.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu)
- [wmma_probe.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu)
- [README.md](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md)
- [REPORT.md（RTX 5060 固定规模）](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md)
- [REPORT.md（k=8 固定规模）](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本技术文档聚焦于 no-overlap 变体内核的设计与实现，围绕以下目标展开：
- 解释 no_overlap_variant_kernel 的创新点：通过无重叠的输入分块布局减少共享内存重复写入，降低访存压力。
- 深入说明 shared_input 的组织方式：kNoOverlapChunkCount=9 的分块策略、kSharedColumns 的内存对齐优化。
- 解析 output_tiles 缓存机制：利用 warp 级同步将 WMMA 结果暂存到共享内存，再统一写回全局输出，减少全局内存访问冲突与冗余。
- 对比 baseline 方法：从内存访问模式与计算效率角度说明改进之处及局限。
- 详述 chunk 循环与数据重排逻辑：column 索引如何映射到共享内存布局，以及候选输出的筛选与提交。
- 提供可操作的优化技巧与调试方法。

## 项目结构
该实验位于 experiments/no-overlap-vs-dual-tessellation 下，包含两个主要内核实现与一个能力探测程序：
- benchmark.cu：实现 k=7 场景下的 baseline 与 no-overlap 变体，并提供测量、正确性验证与资源探测。
- benchmark_k8.cu：实现 k=8 场景下的 baseline 与 no-overlap 变体，便于在“无丢弃”几何下评估无重叠方案的优势。
- wmma_probe.cu：用于确认目标 GPU 支持 FP64 WMMA 8x8x4 指令，作为性能比较的前置门控。

```mermaid
graph TB
A["benchmark.cu<br/>k=7: baseline + no-overlap"] --> B["wmma_probe.cu<br/>FP64 WMMA 能力门"]
C["benchmark_k8.cu<br/>k=8: baseline + no-overlap"] --> B
D["README.md<br/>实验范围与运行命令"] --> A
D --> C
E["results/.../REPORT.md<br/>性能与统计结果"] --> A
E --> C
```

图表来源
- [benchmark.cu:1-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L1-L120)
- [benchmark_k8.cu:1-60](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L1-L60)
- [wmma_probe.cu:1-40](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L1-L40)
- [README.md:1-40](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L40)
- [REPORT.md（RTX 5060 固定规模）:1-20](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L20)
- [REPORT.md（k=8 固定规模）:1-20](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md#L1-L20)

章节来源
- [README.md:1-40](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L40)

## 核心组件
- 常量与几何参数
  - 块尺寸：行 32，列 64（baseline）或 56（variant）。
  - 卷积核长度：kUnitLength=7（k=7）或 8（k=8）。
  - 共享内存列宽：kSharedColumns=7*kDataBlockRows+padding，保证按 4 字节对齐并满足 WMMA 加载步长。
  - 分块数量：kNoOverlapChunkCount=9，表示共享内存中保存 9 个连续的 7 列 chunk。
  - Warp 数与 MMA 次数：kWarpCount=8，kMmaCount=13（k=7）或 16（k=8）。
- 共享内存布局
  - k=7：shared_input[kNoOverlapSharedElements]，每 chunk 占一列段，按 7 列对齐；末尾保留哨兵位用于边界处理。
  - k=8：shared_input[kNoOverlapElements]，连续保存 9 个 8 列 chunk，无额外偏移。
- 输出缓存
  - k=7：output_tiles[kWarpCount][64]，每个 warp 暂存其计算的 64 个候选输出元素，随后按列筛选并提交有效列。
  - k=8：直接通过 wmma::store_matrix_sync 提交全部 64 个结果，无需筛选。
- 权重矩阵
  - 使用 __constant__ 存储两组三角权重矩阵，分别对应上三角与下三角累加路径。

章节来源
- [benchmark.cu:21-54](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L21-L54)
- [benchmark_k8.cu:20-43](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L20-L43)

## 架构总览
下图展示了 no-overlap 变体的整体数据流：输入被划分为 9 个连续 chunk 载入共享内存；每个 warp 负责一段列区间，逐次加载输入片段并与预加载的权重进行 WMMA 累加；结果先存入 warp 级 output_tiles，再通过 warp 同步后写回全局输出。

```mermaid
sequenceDiagram
participant Host as "主机"
participant Kernel as "no_overlap_variant_kernel"
participant Shared as "共享内存 shared_input"
participant WMMA as "WMMA 单元"
participant Cache as "warp级 output_tiles"
participant Global as "全局输出"
Host->>Kernel : 启动内核(网格/线程配置)
Kernel->>Shared : 并行载入输入(9个chunk, 按列对齐)
Kernel->>WMMA : 加载权重(常量内存)
loop 每个warp列区间
Kernel->>WMMA : load_matrix_sync(输入片段)
WMMA-->>Kernel : mma_sync(累加)
Kernel->>Cache : store_matrix_sync(暂存64个候选)
Kernel->>Kernel : __syncwarp()
Kernel->>Global : 按列筛选并提交有效输出
end
```

图表来源
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)
- [benchmark.cu:180-231](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L180-L231)

## 详细组件分析

### no_overlap_variant_kernel（k=7）
- 共享内存组织
  - shared_input 以 9 个 chunk 为单位，每个 chunk 宽度为 kSharedColumns，内部按 7 列对齐；最后一列用于边界哨兵。
  - 初始化阶段对共享内存尾部清零，避免越界读取。
- 数据载入与重排
  - 线程遍历输入区域，将 (row, column) 映射到共享内存中的 (chunk, row_offset, col_offset)。
  - 关键映射公式：shared_index = (column / kUnitLength) * kSharedColumns + kUnitLength * row + column % kUnitLength。
- 计算流程
  - 每个 warp 负责 28 列区间，按 7 列步进；每次迭代加载输入片段并执行 13 次 MMA（上三角），再加载相邻 chunk 并执行 13 次 MMA（下三角）。
  - 结果先写入 output_tiles[warp_id]，然后 __syncwarp() 确保同 warp 内可见。
- 输出提交与筛选
  - 根据 output_column 计算 chunk 与 candidate：chunk = output_column / kUnitLength，candidate = output_column % kUnitLength。
  - 仅当 candidate < 7 时提交，筛除第八列，形成 32x56 的有效输出块。
- 优势与代价
  - 优势：消除了 baseline 中的双 plane 重叠写入，减少了共享内存重复数据与写入带宽。
  - 代价：需要额外的 warp 级缓存与同步；由于每 block 有效输出更少（56 vs 64），覆盖相同域需更多 blocks，导致总体吞吐略低。

```mermaid
flowchart TD
Start(["进入内核"]) --> Load["并行载入输入到 shared_input<br/>9个chunk, 7列对齐"]
Load --> Sync["__syncthreads()"]
Sync --> Loop["warp循环: 每warp处理28列, 步长7"]
Loop --> MMA1["加载输入片段并执行13次上三角MMA"]
MMA1 --> MMA2["加载相邻chunk并执行13次下三角MMA"]
MMA2 --> StoreTile["wmma::store_matrix_sync到output_tiles[warp_id]"]
StoreTile --> SyncWarp["__syncwarp()"]
SyncWarp --> Filter{"candidate < 7 ?"}
Filter --> |是| WriteOut["写回全局输出(有效列)"]
Filter --> |否| Skip["跳过无效列"]
WriteOut --> Next["下一列区间"]
Skip --> Next
Next --> End(["结束"])
```

图表来源
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)
- [benchmark.cu:197-243](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L197-L243)

章节来源
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)

### k8_no_overlap_kernel（k=8）
- 共享内存组织
  - shared_input 保存 9 个连续的 8 列 chunk，无额外偏移；每个 chunk 宽度为 kChunkElements。
- 数据载入与重排
  - 线程遍历输入区域，将 (row, column) 映射到共享内存中的 (chunk, row_offset, col_offset)。
  - 映射公式：shared_index = (column / kStencilLength) * kChunkElements + kStencilLength * row + column % kStencilLength。
- 计算流程
  - 每个 warp 负责 32 列区间，按 8 列步进；每次迭代加载输入片段并执行 16 次 MMA（上三角），再加载相邻 chunk 并执行 16 次 MMA（下三角）。
  - 结果直接通过 wmma::store_matrix_sync 提交到全局输出，无需筛选。
- 优势与代价
  - 优势：在 k=8 几何下，所有候选列均有效，无丢弃；共享内存无重复写入，资源占用更低。
  - 代价：相比 k=7 无重叠，计算量更大（16 vs 13），但吞吐提升明显。

```mermaid
sequenceDiagram
participant Kernel as "k8_no_overlap_kernel"
participant Shared as "共享内存 shared_input"
participant WMMA as "WMMA 单元"
participant Global as "全局输出"
Kernel->>Shared : 并行载入输入(9个8列chunk)
Kernel->>WMMA : 加载权重(常量内存)
loop 每个warp列区间
Kernel->>WMMA : load_matrix_sync(输入片段)
WMMA-->>Kernel : mma_sync(累加)
Kernel->>WMMA : load_matrix_sync(相邻chunk)
WMMA-->>Kernel : mma_sync(累加)
Kernel->>Global : store_matrix_sync(直接提交64个结果)
end
```

图表来源
- [benchmark_k8.cu:142-221](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L142-L221)
- [benchmark_k8.cu:165-219](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L165-L219)

章节来源
- [benchmark_k8.cu:142-221](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L142-L221)

### 与 baseline 的对比
- 内存访问模式
  - baseline：双 plane 共享内存，A plane 保存列 0..63，B plane 保存列 8..71，存在大量重叠写入（约 2184 个重复槽）。
  - no-overlap：单 plane 共享内存，保存 9 个连续 chunk，无重复写入。
- 计算效率
  - k=7：no-overlap 因每 block 有效输出较少（56 vs 64），需更多 blocks 覆盖相同域，导致吞吐约为基线的 87.5%–88.1%。
  - k=8：no-overlap 无丢弃，且共享内存占用更低，达到同 k=8 基线约 1.027 倍吞吐。
- 资源占用
  - no-overlap 静态共享内存更小，寄存器数相近，active blocks/SM 可能受共享内存影响。

章节来源
- [REPORT.md（RTX 5060 固定规模）:1-45](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L45)
- [REPORT.md（k=8 固定规模）:1-72](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md#L1-L72)

## 依赖关系分析
- 模块耦合
  - 内核依赖常量权重矩阵（device_weight_matrices），通过 cudaMemcpyToSymbol 上传。
  - 内核依赖共享内存布局常量（kSharedColumns、kNoOverlapChunkCount 等），这些常量由编译期确定。
  - 输出写入依赖 warp 级同步（__syncwarp），确保 output_tiles 的可见性。
- 外部依赖
  - CUDA Runtime：事件计时、设备属性查询。
  - WMMA API：load_matrix_sync、mma_sync、store_matrix_sync。
- 潜在循环依赖
  - 无直接循环依赖；常量与函数调用关系清晰。

```mermaid
graph LR
A["内核函数"] --> B["常量权重矩阵"]
A --> C["共享内存布局常量"]
A --> D["WMMA API"]
A --> E["CUDA Runtime"]
B --> F["常量内存"]
C --> G["共享内存"]
D --> H["张量核心"]
E --> I["设备属性/事件"]
```

图表来源
- [benchmark.cu:54-54](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L54)
- [benchmark.cu:180-231](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L180-L231)
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

章节来源
- [benchmark.cu:54-54](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L54)
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

## 性能考量
- 共享内存带宽与重复写入
  - no-overlap 消除了 baseline 中的重复写入，减少共享内存带宽压力。
  - k=8 场景下，共享内存槽/有效输出比显著降低（1.37 vs 2.44）。
- 全局内存访问
  - output_tiles 缓存减少全局内存写入冲突，尤其在 k=7 中通过 warp 同步批量提交。
- 计算密度
  - k=8 无重叠方案每 block 执行 1024 条 DMMA，计算密度更高，吞吐提升。
- 实际测量结果
  - k=7：no-overlap 达到基线约 87.5%–88.1% 吞吐。
  - k=8：no-overlap 达到同 k=8 基线约 1.027 倍吞吐。

章节来源
- [REPORT.md（RTX 5060 固定规模）:30-45](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L30-L45)
- [REPORT.md（k=8 固定规模）:34-72](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md#L34-L72)

## 故障排查指南
- 能力门失败
  - 若 FP64 WMMA 8x8x4 未启用，需检查编译目标 sm_120 与驱动版本。
  - 使用 wmma_probe.cu 验证能力，参考其输出 JSON。
- 正确性错误
  - 检查 shared_input 初始化是否完整，尤其是边界哨兵位。
  - 核对 column 映射公式是否正确，避免越界访问。
- 性能异常
  - 检查 output_tiles 同步是否缺失，可能导致数据竞争。
  - 验证共享内存大小是否满足 static_assert 约束。
- 资源不足
  - 若 active blocks/SM 下降，考虑调整共享内存布局或减少寄存器使用。

章节来源
- [wmma_probe.cu:43-99](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L43-L99)
- [benchmark.cu:49-52](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L49-L52)
- [benchmark.cu:154-162](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L154-L162)

## 结论
no-overlap 变体通过无重叠的输入分块布局与 warp 级输出缓存，显著减少了共享内存重复写入与全局内存访问冲突。在 k=7 场景下，由于每 block 有效输出较少，整体吞吐略低于 baseline；但在 k=8 场景下，无丢弃几何使无重叠方案达到优于 baseline 的吞吐。该设计为 stencil 计算提供了灵活的内存布局选择，尤其适用于共享内存受限或写入带宽瓶颈的场景。

## 附录
- 关键常量定义
  - kSharedColumns：共享内存列宽，按 4 字节对齐。
  - kNoOverlapChunkCount：分块数量，k=7 时为 9。
  - kWarpCount：每 block 的 warp 数，通常为 8。
  - kMmaCount：每次迭代的 MMA 次数，k=7 为 13，k=8 为 16。
- 调试建议
  - 使用 CUDA Event 计时区分预热与测量阶段。
  - 打印共享内存布局与 column 映射，验证数据重排正确性。
  - 对比 CPU reference 与 GPU 输出，确保数值误差在容忍范围内。

章节来源
- [benchmark.cu:21-54](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L21-L54)
- [benchmark_k8.cu:20-43](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L20-L43)