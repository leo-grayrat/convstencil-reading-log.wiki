# Baseline内核实现

<cite>
**本文引用的文件**
- [benchmark.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu)
- [wmma_probe.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu)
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
本技术文档围绕 baseline 卷积模板（stencil）内核的实现进行深入解析，重点覆盖以下方面：
- 线程配置策略：32×8 warp 布局与块划分。
- 共享内存双缓冲机制：两平面共享内存的读写时序与同步。
- 查找表优化：lookup_a/lookup_b 的设计原理与地址映射，如何避免 bank conflict。
- WMMA 指令使用模式：weight_fragments 预加载、accumulator 累加过程。
- kMmaCount=13 的设计考虑与权衡。
- 关键步骤的代码片段路径：数据加载、计算、存储。
- baseline 方法的性能特征与适用场景。

## 项目结构
该基准测试与内核位于 experiments/no-overlap-vs-dual-tessellation/src 目录下，核心实现集中在 benchmark.cu；wmma_probe.cu 提供 WMMA 基础验证能力。

```mermaid
graph TB
A["benchmark.cu<br/>baseline/variant 内核与测试框架"] --> B["convstencil_baseline_kernel<br/>baseline 卷积核"]
A --> C["no_overlap_variant_kernel<br/>无重叠变体核"]
A --> D["make_weight_matrices / make_baseline_lookups<br/>权重矩阵与查找表生成"]
E["wmma_probe.cu<br/>WMMA 基本算子验证"] --> F["fp64_wmma_probe<br/>8x8x4 WMMA 示例"]
```

图表来源
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)
- [benchmark.cu:259-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L314)
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

章节来源
- [benchmark.cu:1-1030](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L1-L1030)
- [wmma_probe.cu:1-100](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L1-L100)

## 核心组件
- convstencil_baseline_kernel：baseline 卷积核，负责将输入分块载入共享内存，利用 WMMA 进行高效乘加计算并写回输出。
- no_overlap_variant_kernel：对比实现的“无重叠”变体核，用于性能对比与实验控制。
- 权重矩阵构造：make_weight_matrices 将一维卷积核权重组织为适合 WMMA 的矩阵形式。
- 查找表生成：make_baseline_lookups 生成 lookup_a/lookup_b，将全局坐标映射到共享内存布局，规避 bank conflict。
- WMMA 探针：wmma_probe.cu 中的 fp64_wmma_probe 用于验证 WMMA 在目标设备上的行为。

章节来源
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)
- [benchmark.cu:259-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L314)
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

## 架构总览
baseline 内核采用“块级并行 + 线程束内多 warp 协作”的策略：
- 网格维度：按行方向以 32 为一层，列方向按 block 宽度切分。
- 线程块：每块包含 32×8 = 256 个线程，划分为 8 个 warp，每个 warp 负责一个水平条带（宽度 28）。
- 共享内存：双缓冲（两平面），分别承载两组不同偏移的输入片段，配合两次 WMMA 累加。
- 权重：预先装载至寄存器数组 weight_fragments[2][kMmaCount]，每次 load_matrix_sync 从常量内存取一段 8×4 的权重片。
- 计算：对每个 warp 的水平位置，先清空 accumulator，再循环 kMmaCount 次，分别从两个共享平面加载输入片段并与对应权重片做 WMMA 累加。
- 存储：将 accumulator 结果写入输出对应位置。

```mermaid
sequenceDiagram
participant Host as "主机"
participant Kernel as "convstencil_baseline_kernel"
participant SMEM as "共享内存(双缓冲)"
participant WMMA as "WMMA单元"
participant ConstMem as "常量内存(权重)"
participant Out as "输出内存"
Host->>Kernel : 启动 kernel(grid, 32*8)
Kernel->>SMEM : 将输入按 lookup_a/lookup_b 映射写入两平面
Kernel->>ConstMem : 预加载 weight_fragments[2][kMmaCount]
loop 每个warp的水平步长(28)
Kernel->>WMMA : fill_fragment(accumulator, 0)
loop kMmaCount次
Kernel->>SMEM : load_matrix_sync(input_fragment, plane0)
Kernel->>WMMA : mma_sync(accumulator, input_fragment, weight0)
Kernel->>SMEM : load_matrix_sync(input_fragment, plane1)
Kernel->>WMMA : mma_sync(accumulator, input_fragment, weight1)
end
Kernel->>Out : store_matrix_sync(accumulator)
end
```

图表来源
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [benchmark.cu:259-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L314)

## 详细组件分析

### 线程配置策略（32×8 warp 布局）
- 块大小：blockDim.x = 32 × kWarpCount = 256。
- 每个 warp 处理一个宽度为 28 的水平条带，通过 column 起始于 warp_id * 28，步进 kUnitLength = 7，共 4 次迭代覆盖 28 列。
- 这种设计使每个 warp 能独立维护自己的 accumulator 和局部状态，减少跨 warp 同步开销。

章节来源
- [benchmark.cu:23-43](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L23-L43)
- [benchmark.cu:106-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L106-L140)

### 共享内存双缓冲机制
- 共享内存声明为 double shared_memory[2][kSharedPlaneElements]，两平面分别用于不同偏移的输入片段。
- 数据载入阶段：线程将输入按 lookup_a/lookup_b 映射写入两平面，随后 __syncthreads() 保证所有线程完成写入。
- 计算阶段：每个 warp 先从 plane0 加载输入片段并进行一组 WMMA 累加，再从 plane1 加载另一组片段继续累加，从而在一次 warp 迭代中完成两次乘加。
- 优势：隐藏访存延迟，提高 WMMA 吞吐；两平面错位布局有助于规避 bank conflict。

章节来源
- [benchmark.cu:69-86](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L69-L86)
- [benchmark.cu:112-133](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L112-L133)

### 查找表优化与 bank conflict 规避
- lookup_a/lookup_b 由 make_baseline_lookups 生成，将 (row, column) 的全局索引映射到共享内存的一维索引。
- 映射规则：
  - 对于某些列条件（如 (column+1)%8 != 0 且边界限制），lookup_a 将元素放入共享内存的特定行列位置，使得同一 warp 内相邻线程访问的共享内存地址在不同 bank 上分布更均匀。
  - 对于另一些列条件（如 (column+2)%8 != 0），lookup_b 将元素放入另一个平面，形成错位布局，进一步分散冲突。
- 未命中条件的索引被置为哨兵值 sentinel，避免非法访问。
- 效果：通过精心设计的二维到一维映射，降低共享内存 bank conflict，提升访存带宽利用率。

```mermaid
flowchart TD
Start(["开始"]) --> ForEach["遍历(row, column)"]
ForEach --> CheckA{"满足A条件?"}
CheckA --> |是| MapA["计算shared_index并写入lookup_a"]
CheckA --> |否| SetSentinelA["lookup_a[index]=sentinel"]
ForEach --> CheckB{"满足B条件?"}
CheckB --> |是| MapB["计算shared_index并写入lookup_b"]
CheckB --> |否| SetSentinelB["lookup_b[index]=sentinel"]
MapA --> Next["下一个(index)"]
MapB --> Next
SetSentinelA --> Next
SetSentinelB --> Next
Next --> End(["结束"])
```

图表来源
- [benchmark.cu:291-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L314)

章节来源
- [benchmark.cu:291-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L314)

### WMMA 指令使用模式
- 权重预加载：
  - 在计算前，每个线程将 kMmaCount 个权重片段从常量内存加载到寄存器数组 weight_fragments[2][kMmaCount]。
  - 权重矩阵由 make_weight_matrices 构造，按三角形权重展开为两段矩阵，分别对应上下三角或不同方向的卷积贡献。
- 输入片段加载：
  - 每个 warp 在循环中从共享内存加载 8×4 的输入片段到 input_fragment。
- 累加过程：
  - 对每个 compute_index，执行 wmma::mma_sync(accumulator, input_fragment, weight_fragments[plane][compute_index], accumulator)。
  - 先对 plane0 的所有 compute_index 累加，再对 plane1 的所有 compute_index 累加，最终得到完整结果。
- 存储：
  - 将 accumulator 写回输出对应位置，步长为 kTensorDimension。

```mermaid
sequenceDiagram
participant W as "Warp"
participant Reg as "寄存器(weight_fragments)"
participant S as "共享内存(plane0/1)"
participant M as "WMMA"
participant O as "输出"
W->>Reg : 预加载kMmaCount个权重片段
loop 每个warp水平步长(28)
W->>M : fill_fragment(accumulator, 0)
loop kMmaCount次
W->>S : load_matrix_sync(input_fragment, plane0)
W->>M : mma_sync(accumulator, input_fragment, weight0)
W->>S : load_matrix_sync(input_fragment, plane1)
W->>M : mma_sync(accumulator, input_fragment, weight1)
end
W->>O : store_matrix_sync(accumulator)
end
```

图表来源
- [benchmark.cu:88-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L88-L141)
- [benchmark.cu:259-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L289)

章节来源
- [benchmark.cu:88-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L88-L141)
- [benchmark.cu:259-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L289)

### kMmaCount=13 的设计考虑
- 作用：kMmaCount 表示每个 warp 在每个共享平面上执行的 WMMA 次数，决定一次 warp 迭代覆盖的卷积核长度与计算粒度。
- 选择依据：
  - 与共享内存布局、warp 水平步长（28）、以及权重矩阵尺寸（kWeightRows、kTensorDimension）共同约束，确保 input_fragment 与 weight_fragments 对齐且无越界。
  - static_assert 检查 kLastInputFragmentIndex < kSharedPlaneElements，保证共享内存足够容纳最后一个输入片段。
  - 平衡访存与计算：更大的 kMmaCount 可减少循环次数但增加寄存器压力；更小则增加访存频次。13 是在当前布局下的折中值。
- 影响：直接影响吞吐量与占用率，需结合设备资源（寄存器、共享内存）评估。

章节来源
- [benchmark.cu:23-53](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L23-L53)
- [benchmark.cu:106-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L106-L140)

### 关键步骤代码片段路径
- 数据加载（输入到共享内存）：
  - [benchmark.cu:75-86](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L75-L86)
- 权重预加载（常量内存到寄存器）：
  - [benchmark.cu:88-101](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L88-L101)
- WMMA 累加（两平面）：
  - [benchmark.cu:111-133](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L111-L133)
- 结果存储（accumulator 到输出）：
  - [benchmark.cu:134-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L134-L140)
- 查找表生成（规避 bank conflict）：
  - [benchmark.cu:291-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L314)
- 权重矩阵构造（三角形权重）：
  - [benchmark.cu:268-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L289)

章节来源
- [benchmark.cu:75-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L75-L140)
- [benchmark.cu:268-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L314)

## 依赖关系分析
- 内核依赖：
  - CUDA 运行时与 WMMA 头文件。
  - 常量内存中的权重矩阵 device_weight_matrices。
  - 共享内存双缓冲与查找表。
- 外部依赖：
  - 主机端函数生成权重矩阵与查找表，并在运行前拷贝到设备。
  - 测试框架提供测量、正确性验证与资源探测。

```mermaid
graph LR
Host["主机代码"] --> Gen["make_weight_matrices / make_baseline_lookups"]
Host --> Launch["launch_selected_kernel_on_grid"]
Launch --> Kernel["convstencil_baseline_kernel"]
Kernel --> Shared["共享内存(双缓冲)"]
Kernel --> WMMA["WMMA 指令"]
Kernel --> Const["常量内存(权重)"]
Kernel --> Out["输出内存"]
```

图表来源
- [benchmark.cu:259-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L314)
- [benchmark.cu:407-431](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L407-L431)

章节来源
- [benchmark.cu:259-314](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L259-L314)
- [benchmark.cu:407-431](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L407-L431)

## 性能考量
- 访存模式：
  - 通过查找表将输入重排到共享内存，减少 bank conflict，提高带宽利用率。
  - 双缓冲允许在计算时隐藏下一批数据的加载延迟。
- 计算密度：
  - WMMA 8×8×4 在双精度下提供高吞吐，kMmaCount=13 平衡了寄存器压力与访存次数。
- 占用率与资源：
  - 通过 cudaOccupancyMaxActiveBlocksPerMultiprocessor 可评估活跃块数与最大并发 warp 数，指导调优。
- 适用场景：
  - 适用于中等规模 stencil 计算，尤其是需要高精度（double）的场景。
  - 当输入尺寸能被块大小整除且共享内存布局稳定时表现最佳。

章节来源
- [benchmark.cu:336-404](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L336-L404)

## 故障排查指南
- 常见错误：
  - 共享内存越界：检查 kLastInputFragmentIndex 与 kSharedPlaneElements 的断言。
  - 权重矩阵尺寸不匹配：确认 kWeightRows、kTensorDimension 与 WMMA 片段一致。
  - 查找表哨兵值导致空读：确保条件判断与边界处理正确。
- 调试建议：
  - 使用 wmma_probe.cu 验证 WMMA 在目标设备上的数值行为。
  - 通过 run_resource_probe 获取寄存器、共享内存占用与最大活跃块数，调整参数。
  - 使用 run_correctness 比较 GPU 与 CPU 参考实现的最大绝对误差。

章节来源
- [benchmark.cu:336-404](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L336-L404)
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)
- [benchmark.cu:868-989](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L868-L989)

## 结论
baseline 内核通过 32×8 的 warp 布局、共享内存双缓冲、查找表优化与 WMMA 的高效乘加，实现了高性能的 stencil 计算。kMmaCount=13 的选择在当前布局下平衡了寄存器压力与访存频率，确保了良好的吞吐与稳定性。该方法适用于需要高精度与稳定性能的卷积模板场景，尤其在输入尺寸规整、共享内存布局稳定的情况下表现优异。

## 附录
- 相关工具与脚本：
  - 资源探测：run_resource_probe
  - 正确性验证：run_correctness
  - 性能测量：time_kernel / time_kernel_on_grid
- 参考实现来源：
  - baseline 内核、查找表布局与三角形权重构造改编自 Microsoft ConvStencil 的 gpu.cu。

章节来源
- [benchmark.cu:336-404](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L336-L404)
- [benchmark.cu:868-989](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L868-L989)
- [benchmark.cu:1-5](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L1-L5)