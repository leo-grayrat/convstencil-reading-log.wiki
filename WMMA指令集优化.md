# WMMA指令集优化

<cite>
**本文引用的文件**
- [wmma_probe.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu)
- [benchmark.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu)
- [benchmark_k8.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu)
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
本技术文档围绕 NVIDIA Tensor Core 的 WMMA（Warp-level Matrix Multiply-Accumulate）指令集，聚焦 FP64 8x8x4 操作模式在卷积模板计算中的使用。基于仓库中提供的 CUDA 内核与实验代码，本文系统解释 wmma::fragment、wmma::load_matrix_sync、wmma::mma_sync、wmma::store_matrix_sync 等关键 API 的使用方式；分析权重矩阵预加载到设备常量内存的策略与收益；给出可复用的内核组织范式、参数配置要点与内存访问优化建议；并总结寄存器占用、共享内存 bank 冲突规避等常见陷阱与调优技巧。

## 项目结构
该仓库的实验位于 experiments/no-overlap-vs-dual-tessellation 目录下，包含：
- 能力探测与最小示例：wmma_probe.cu，验证 sm_120 目标下 FP64 DMMA.8x8x4 是否可用。
- 两套对比内核：benchmark.cu（k=7 双平面基线与无重叠变体）、benchmark_k8.cu（k=8 双平面基线与无重叠变体）。
- 运行说明与结果报告：README.md 与 results 下的 REPORT.md，提供硬件、编译目标、正确性与吞吐数据。

```mermaid
graph TB
A["wmma_probe.cu<br/>FP64 WMMA 能力探测"] --> B["benchmark.cu<br/>k=7 双平面基线 / 无重叠变体"]
A --> C["benchmark_k8.cu<br/>k=8 双平面基线 / 无重叠变体"]
B --> D["results/.../REPORT.md<br/>性能与正确性报告"]
C --> D
E["README.md<br/>运行与边界说明"] --> B
E --> C
```

图表来源
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [benchmark_k8.cu:52-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L52-L140)
- [README.md:1-102](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L102)

章节来源
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [benchmark_k8.cu:52-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L52-L140)
- [README.md:1-102](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L102)

## 核心组件
- WMMA 片段与算子
  - wmma::fragment：定义 A/B/C 矩阵片段类型，用于承载 8x8x4 的 FP64 数据块。
  - wmma::load_matrix_sync：将全局或共享内存中的数据按行/列主序装载进 fragment。
  - wmma::fill_fragment：初始化累加器为 0，确保每次 tile 计算的起始值正确。
  - wmma::mma_sync：执行一次 8x8x4 的 FP64 矩阵乘累加。
  - wmma::store_matrix_sync：将累加结果写回全局内存或中间缓冲。

- 权重矩阵预加载策略
  - 使用 __constant__ double device_weight_matrices[...] 存储三角权重矩阵的两组切片。
  - 每个 warp 在计算前一次性将所需权重片段从常量内存载入寄存器级 fragment，避免重复访存。
  - 常量内存对广播友好，适合多线程/多 warp 读取相同权重片段的场景。

- 输入数据布局与共享内存
  - 基线方案采用双 plane 共享内存布局，分别保存相邻列窗口以支持滑动卷积。
  - 无重叠变体通过紧凑的连续 chunk 布局减少重复写入，降低共享内存压力。

章节来源
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)
- [benchmark.cu:54-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L141)
- [benchmark_k8.cu:43-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L43-L140)

## 架构总览
下图展示了一个典型 warp 内 WMMA 计算流程：从共享内存装载输入片段，从常量内存装载权重片段，执行多次 mma_sync，最后写出结果。

```mermaid
sequenceDiagram
participant T as "线程束(32线程)"
participant SM as "共享内存"
participant CM as "常量内存"
participant REG as "寄存器片段"
participant TC as "Tensor Core(WMMA)"
T->>SM : "装载输入片段(A)"
T->>CM : "装载权重片段(B)"
T->>REG : "填充累加器(C)=0"
loop 多次DMMA
T->>TC : "C = C + A * B (8x8x4)"
TC-->>T : "更新后的C"
end
T->>SM : "暂存输出(可选)"
T->>全局内存 : "store_matrix_sync 写出结果"
```

图表来源
- [benchmark.cu:88-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L88-L141)
- [benchmark_k8.cu:85-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L85-L140)

## 详细组件分析

### 组件A：FP64 WMMA 能力探测内核
- 目的：验证 sm_120 目标下是否生成并执行 FP64 DMMA.8x8x4。
- 关键点：
  - 声明 A/B/C 片段类型为 double，尺寸 8x8x4。
  - 使用 load_matrix_sync 装载 A、B，fill_fragment 清零 C，mma_sync 执行一次乘累加，store_matrix_sync 写出结果。
  - 主机端检查 compute capability 与数值正确性。

```mermaid
flowchart TD
Start(["启动内核"]) --> LoadA["load_matrix_sync(A)"]
LoadA --> LoadB["load_matrix_sync(B)"]
LoadB --> InitC["fill_fragment(C, 0)"]
InitC --> MMA["mma_sync(C, A, B, C)"]
MMA --> Store["store_matrix_sync(C)"]
Store --> End(["结束"])
```

图表来源
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

章节来源
- [wmma_probe.cu:27-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L27-L39)

### 组件B：k=7 双平面基线内核
- 目标：实现 Box-2D49P 风格的卷积，使用双 plane 共享内存与 WMMA。
- 关键点：
  - 共享内存 shared_memory[2][...] 分别存放两列窗口，便于滑动卷积。
  - 权重片段 weight_fragments[2][kMmaCount] 从常量内存 device_weight_matrices 批量加载。
  - 每 warp 处理多个输出列，循环中交替从两个 plane 装载输入片段并执行 mma_sync。
  - store_matrix_sync 直接写出结果到全局内存。

```mermaid
sequenceDiagram
participant W as "Warp"
participant SH as "共享内存(双plane)"
participant CW as "常量内存(权重)"
participant ACC as "累加器片段"
participant IN as "输入片段"
W->>CW : "批量加载权重片段(weight_fragments)"
loop 每个输出列
W->>SH : "装载输入片段(IN) from plane 0"
W->>ACC : "fill_fragment(0)"
loop kMmaCount
W->>W : "mma_sync(ACC, IN, weight_fragments[0])"
end
W->>SH : "装载输入片段(IN) from plane 1"
loop kMmaCount
W->>W : "mma_sync(ACC, IN, weight_fragments[1])"
end
W->>全局内存 : "store_matrix_sync(ACC)"
end
```

图表来源
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)

章节来源
- [benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)

### 组件C：k=7 无重叠变体内核
- 目标：使用紧凑的连续 chunk 布局，减少共享内存重复写入。
- 关键点：
  - 共享内存 shared_input 保存连续 chunk，避免双 plane 的冗余副本。
  - 同样从常量内存加载权重片段，并在循环中执行 mma_sync。
  - 输出先写入 warp 级输出缓冲 output_tiles[warp_id]，再按 lane 写出到全局内存，减少竞争。

```mermaid
flowchart TD
S["启动"] --> LdIn["装载输入到shared_input(连续chunk)"]
LdIn --> LdWt["从常量内存加载权重片段"]
LdWt --> LoopCol{"遍历输出列"}
LoopCol --> |是| AccInit["fill_fragment(0)"]
AccInit --> MMA0["多次mma_sync(plane 0)"]
MMA0 --> MMA1["多次mma_sync(plane 1)"]
MMA1 --> StoreTile["store_matrix_sync到output_tiles"]
StoreTile --> WriteOut["lane并行写出到全局内存"]
WriteOut --> LoopCol
LoopCol --> |否| End["结束"]
```

图表来源
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)

章节来源
- [benchmark.cu:143-245](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L143-L245)

### 组件D：k=8 双平面基线与无重叠内核
- 目标：在 k=8 情况下比较论文式双平面与原始无重叠方案的差异。
- 关键点：
  - 共享内存布局与 k=7 类似，但针对 k=8 调整了 chunk 大小与索引映射。
  - 权重片段仍从常量内存加载，每个 warp 执行更多次 mma_sync（kMmaCount=16）。
  - 无重叠版本显著减少共享内存重复写入，提升有效吞吐。

```mermaid
classDiagram
class K8_Baseline {
+shared_memory[2][...]
+weight_fragments[2][16]
+accumulator
+input_fragment
+compute_loop()
}
class K8_NoOverlap {
+shared_input[...]
+weight_fragments[2][16]
+accumulator
+input_fragment
+compute_loop()
}
K8_Baseline --> "使用" 常量内存 : "device_weight_matrices"
K8_NoOverlap --> "使用" 常量内存 : "device_weight_matrices"
```

图表来源
- [benchmark_k8.cu:52-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L52-L140)
- [benchmark_k8.cu:142-221](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L142-L221)

章节来源
- [benchmark_k8.cu:52-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L52-L140)
- [benchmark_k8.cu:142-221](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L142-L221)

## 依赖关系分析
- 常量内存依赖
  - device_weight_matrices 被多个内核共享，作为权重源。其内容在主机端构造后通过 cudaMemcpyToSymbol 上传。
  - 优点：常量内存带宽高、广播友好，适合多 warp 读取相同权重片段。
  - 注意：常量内存容量有限，需合理切分权重矩阵以满足 8x8x4 片段需求。

- 共享内存依赖
  - 基线方案的双 plane 共享内存存在重复写入，但有利于滑动卷积的自然映射。
  - 无重叠方案通过紧凑布局减少重复写入，降低共享内存压力，提高吞吐。

- 寄存器与占用
  - 两个内核均保持较高寄存器使用率，active blocks/SM 通常为 2，表明寄存器与共享内存占用限制了并发度。
  - 通过展开循环与批量加载权重片段，减少访存开销，提高指令级并行。

```mermaid
graph LR
CM["常量内存<br/>device_weight_matrices"] --> KF["内核函数"]
SH["共享内存<br/>输入/输出缓冲"] --> KF
KF --> GM["全局内存<br/>输入/输出"]
KF --> REG["寄存器<br/>片段/累加器"]
KF --> TC["WMMA(Tensor Core)"]
```

图表来源
- [benchmark.cu:54-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L141)
- [benchmark_k8.cu:43-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L43-L140)

章节来源
- [benchmark.cu:54-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L141)
- [benchmark_k8.cu:43-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L43-L140)

## 性能考量
- 常量内存预加载权重
  - 将权重矩阵预先拷贝到 device_weight_matrices，内核中批量加载到寄存器片段，避免重复访存。
  - 常量内存对广播友好，适合多 warp 同时读取相同权重片段。

- 共享内存布局优化
  - 基线双 plane 布局便于滑动卷积，但存在重复写入；无重叠布局减少重复，提升吞吐。
  - 注意共享内存 bank 冲突：对齐与步幅设计应避免同一 bank 内的冲突访问。

- 寄存器使用与展开
  - 使用 #pragma unroll 展开权重加载与 mma_sync 循环，减少分支与调度开销。
  - 控制寄存器数量以避免降低 active blocks/SM。

- 输出写入优化
  - 无重叠变体先将结果写入 warp 级缓冲 output_tiles，再按 lane 写出，减少全局内存竞争。
  - 使用 store_matrix_sync 直接写出 8x8 结果块，提高吞吐。

- 实际性能趋势
  - 在 RTX 5060 Laptop 上，k=7 无重叠方案达到基线的约 88% 吞吐；k=8 无重叠方案在同几何下达到基线的约 102.7% 吞吐。
  - 差异主要来自共享内存重复写入与 block 覆盖效率。

章节来源
- [REPORT.md（RTX 5060 固定规模）:1-55](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L55)
- [REPORT.md（k=8 固定规模）:1-95](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md#L1-L95)

## 故障排查指南
- 能力门失败
  - 若 sm_120 目标未生成 FP64 DMMA.8x8x4，需检查编译器选项与 GPU 架构支持。
  - 参考 wmma_probe.cu 的能力探测逻辑，确认 compute capability 与数值正确性。

- 常量内存溢出
  - device_weight_matrices 容量有限，需确保权重矩阵切分符合 8x8x4 片段需求。
  - 若出现运行时错误，检查 cudaMemcpyToSymbol 的大小与偏移。

- 共享内存 bank 冲突
  - 若性能异常，检查共享内存索引映射是否导致同 bank 冲突。
  - 可通过调整步幅或添加 padding 缓解冲突。

- 寄存器溢出
  - 若 active blocks/SM 过低，考虑减少寄存器使用或合并循环。
  - 使用 cudaFuncGetAttributes 查询寄存器占用，评估优化空间。

章节来源
- [wmma_probe.cu:43-99](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L43-L99)
- [benchmark.cu:336-405](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L336-L405)
- [benchmark_k8.cu:460-504](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L460-L504)

## 结论
本仓库提供了完整的 FP64 WMMA 8x8x4 实现与实验，展示了常量内存预加载权重、共享内存布局优化与寄存器展开等关键技术。在 k=7 场景下，无重叠方案因额外 block 覆盖导致吞吐略低；在 k=8 场景下，无重叠方案凭借更少的共享内存重复写入与更高效的输出提交，达到略高于基线的吞吐。这些结果为后续 stencil 计算优化提供了可复用的范式与实证依据。

## 附录
- 关键 API 使用路径
  - wmma::fragment 声明与使用：[wmma_probe.cu:30-32](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/wmma_probe.cu#L30-L32)
  - wmma::load_matrix_sync 调用：[benchmark.cu:92-101](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L92-L101)
  - wmma::mma_sync 调用：[benchmark.cu:116-133](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L116-L133)
  - wmma::store_matrix_sync 调用：[benchmark.cu:134-140](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L134-L140)
  - 常量内存权重加载：[benchmark.cu:54-101](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L54-L101)

- 性能与资源报告
  - RTX 5060 固定规模报告：[REPORT.md（RTX 5060 固定规模）:1-55](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L55)
  - k=8 固定规模报告：[REPORT.md（k=8 固定规模）:1-95](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/k8-rtx5060-2026-08-20/REPORT.md#L1-L95)