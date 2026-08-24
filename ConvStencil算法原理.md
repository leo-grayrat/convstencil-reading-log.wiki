# ConvStencil算法原理

<cite>
**本文引用的文件**
- [translation/ConvStencil_中文精细翻译.md](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu)
- [experiments/no-overlap-vs-dual-tessellation/README.md](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md)
- [experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md)
- [demos/convstencil_fig1_fig2_explainer_v3.html](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/demos/convstencil_fig1_fig2_explainer_v3.html)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本技术文档围绕 ConvStencil 的核心思想展开：将模板计算（stencil computation）转换为张量核心偏好的矩阵乘法，从而在 GPU 上获得更高吞吐。重点解释以下问题：
- 传统 im2row 的冗余与浪费；
- stencil2row 如何通过数据重排减少重复访问；
- 双重镶嵌（Dual Tessellation）如何把 A、B 两个矩阵拼出完整结果；
- 7×7 卷积核到 8×8 矩阵乘法的映射、权重矩阵构造与查找表使用；
- 输入组织方式与内存布局优化策略；
- 面向初学者的直观解释与面向资深开发者的实现细节。

## 项目结构
该仓库包含论文精译、交互式演示、以及针对“无重叠 vs 双重镶嵌”的可复现实验代码与报告。关键位置如下：
- 理论说明与公式：精译文档系统阐述 im2row、stencil2row、双重镶嵌、查找表与脏数据填充等概念；
- 可执行实验：CUDA 内核、权重矩阵构造、查找表生成、WMMA 调用流程；
- 可视化演示：通过网页动态展示 im2row 冗余、stencil2row 重排与双重镶嵌过程；
- 实验报告：固定规模下的性能对比与统计结论。

```mermaid
graph TB
A["论文精译<br/>translation/ConvStencil_中文精细翻译.md"] --> B["交互演示<br/>demos/convstencil_fig1_fig2_explainer_v3.html"]
C["基准与变体内核<br/>experiments/.../src/benchmark.cu"] --> D["k=8 对照内核<br/>experiments/.../src/benchmark_k8.cu"]
C --> E["实验说明与运行脚本<br/>experiments/.../README.md"]
C --> F["实验结果与报告<br/>experiments/.../results/.../REPORT.md"]
B -.-> C
B -.-> D
```

图表来源
- [translation/ConvStencil_中文精细翻译.md:1-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L1-L120)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:1-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L1-L120)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu:60-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark_k8.cu#L60-L120)
- [experiments/no-overlap-vs-dual-tessellation/README.md:1-102](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L102)
- [experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md:1-55](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L55)
- [demos/convstencil_fig1_fig2_explainer_v3.html:1-200](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/demos/convstencil_fig1_fig2_explainer_v3.html#L1-L200)

章节来源
- [translation/ConvStencil_中文精细翻译.md:25-84](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L25-L84)
- [experiments/no-overlap-vs-dual-tessellation/README.md:1-102](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L1-L102)

## 核心组件
- 数据重排：stencil2row，避免 im2row 的全量窗口复制；
- 计算组织：双重镶嵌（Dual Tessellation），用 A、B 两半拼出完整结果；
- 权重矩阵：下三角与上三角两套权重，适配 A、B 的不同有效区域；
- 查找表：预计算共享内存索引，避免运行时除法与取模；
- 脏数据填充：消除共享内存冲突并去除条件分支；
- WMMA 路径：FP64 8×8×4 矩阵乘加序列，按块组织线程与 warp。

章节来源
- [translation/ConvStencil_中文精细翻译.md:166-175](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L166-L175)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:23-54](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L23-L54)

## 架构总览
ConvStencil 的整体流程可以概括为：从全局内存读取原始输入 → 在共享内存中按 stencil2row 规则组织小块 → 加载预计算的权重片段 → 以 WMMA 进行两次互补的矩阵乘累加 → 写回输出。

```mermaid
sequenceDiagram
participant Host as "主机"
participant Kernel as "GPU内核"
participant SMEM as "共享内存"
participant TCU as "张量核心(WMMA)"
participant Mem as "全局内存"
Host->>Kernel : 准备输入、权重、查找表
Kernel->>Mem : 读取原始输入块
Kernel->>SMEM : 按 stencil2row 写入A/B小块
Kernel->>TCU : 加载权重片段(下三角/上三角)
loop 每个列步长
Kernel->>TCU : 从SMEM加载输入片段
TCU-->>Kernel : 部分结果A(下三角权重)
Kernel->>TCU : 从SMEM加载输入片段
TCU-->>Kernel : 部分结果B(上三角权重)
Kernel->>Kernel : 累加A+B
end
Kernel->>Mem : 写回输出块
```

图表来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [translation/ConvStencil_中文精细翻译.md:225-423](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L225-L423)

## 详细组件分析

### 1) im2row 的冗余与 stencil2row 的优化
- 传统 im2row 会为每个滑动窗口复制一行，导致大量重复数据，尤其单通道单模板场景下，展开成本无法被多核分摊；
- stencil2row 只保留两条基准行（A、B），中间窗口的数据顺序可从这两条基准行拼接得到，显著降低空间与搬运开销；
- 实际实现中不预先构建完整的 A、B 矩阵，而是在共享内存中按需整理当前小块，避免额外全局内存读写。

```mermaid
flowchart TD
Start(["开始"]) --> Read["从全局内存读入原始输入块"]
Read --> MapA["按 stencil2row_A 映射到共享内存A"]
Read --> MapB["按 stencil2row_B 映射到共享内存B"]
MapA --> TileA["取出A的小块(8行×n^2列)"]
MapB --> TileB["取出B的小块(8行×n^2列)"]
TileA --> MMA_A["与下三角权重做MMMA"]
TileB --> MMA_B["与上三角权重做MMMA"]
MMA_A --> Merge["累加A与B的部分结果"]
MMA_B --> Merge
Merge --> End(["结束"])
```

图表来源
- [translation/ConvStencil_中文精细翻译.md:225-363](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L225-L363)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:75-86](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L75-L86)

章节来源
- [translation/ConvStencil_中文精细翻译.md:130-163](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L130-L163)
- [translation/ConvStencil_中文精细翻译.md:225-363](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L225-L363)

### 2) 双重镶嵌（Dual Tessellation）的工作原理
- 每次计算分为两步：先用 A 与下三角权重计算一部分结果，再用 B 与上三角权重计算另一部分，最后累加得到完整结果；
- 权重矩阵设计为互补的三角形结构，使 A、B 两部分在位置上对齐；
- 对于小模板，可通过“计算模板融合”合并多轮计算，提高张量核心利用率。

```mermaid
classDiagram
class WeightMatrix {
+下三角权重
+上三角权重
+构造方法()
}
class DualTessellation {
+计算A部分()
+计算B部分()
+累加结果()
}
class SharedMemory {
+A小块
+B小块
+填充位
}
DualTessellation --> WeightMatrix : "加载权重片段"
DualTessellation --> SharedMemory : "读取输入片段"
```

图表来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:268-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L289)
- [translation/ConvStencil_中文精细翻译.md:367-423](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L367-L423)

章节来源
- [translation/ConvStencil_中文精细翻译.md:367-423](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L367-L423)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:103-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L103-L141)

### 3) 7×7 卷积核到 8×8 矩阵乘法的映射
- 双精度张量核心一次处理 8×8×4 的矩阵乘加；
- 对 7×7 模板，A 的小块为 8×49，需拆分为多个 8×8 的 WMMA 操作；
- 权重矩阵按列组织，每列对应一个输出通道（此处为单通道），并通过下三角/上三角结构分别匹配 A、B 的有效区域；
- 查找表用于将共享内存中的线性索引映射到带填充的布局，避免运行时地址计算。

```mermaid
flowchart TD
K["7x7权重"] --> WMat["构造下三角/上三角权重矩阵"]
Inp["输入小块(8行)"] --> LoadA["加载A片段(8x8)"]
Inp --> LoadB["加载B片段(8x8)"]
WMat --> MMA1["WMMA: A × 下三角权重"]
WMat --> MMA2["WMMA: B × 上三角权重"]
MMA1 --> Acc["累加器"]
MMA2 --> Acc
Acc --> Out["写回输出"]
```

图表来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:268-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L289)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:103-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L103-L141)

章节来源
- [translation/ConvStencil_中文精细翻译.md:377-423](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L377-L423)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:268-289](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L289)

### 4) 权重矩阵构造方法与查找表的使用
- 权重矩阵构造：根据模板权重，按列生成下三角与上三角两套权重片段，确保 A、B 两部分在不同列上有不同的有效权重；
- 查找表：在 CPU 侧预计算共享内存索引，GPU 端直接查表写入，避免除法和取模；
- 脏数据填充：在每行后增加少量填充位，改变共享内存布局，减少读取冲突，并将无用数据写入填充区，消除条件判断。

```mermaid
sequenceDiagram
participant CPU as "CPU"
participant GPU as "GPU内核"
participant LUT as "查找表"
participant SM as "共享内存"
CPU->>CPU : 生成权重矩阵(下三角/上三角)
CPU->>GPU : 拷贝权重到常量内存
CPU->>GPU : 拷贝查找表
GPU->>LUT : 查询共享内存目标索引
GPU->>SM : 写入输入数据(含填充)
GPU->>GPU : 加载权重片段
GPU->>GPU : 执行WMMA并累加
```

图表来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:291-306](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L306)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:69-86](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L69-L86)

章节来源
- [translation/ConvStencil_中文精细翻译.md:498-537](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L498-L537)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:291-306](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L306)

### 5) 输入数据的组织方式与内存布局优化
- 输入块按 block 划分，每个 block 负责一块输出区域；
- 共享内存采用带填充的布局，避免共享内存 bank 冲突；
- 通过查找表将输入元素映射到共享内存的目标位置，保证后续 WMMA 读取时连续且无冲突；
- 输出写回时按 WMMA 的行列主序存储，便于后续处理或显示。

```mermaid
flowchart TD
Block["Block分配"] --> LoadInp["读取输入块到寄存器/共享内存"]
LoadInp --> MapIdx["通过查找表映射到共享内存"]
MapIdx --> Pad["写入填充位"]
Pad --> LoadW["加载权重片段"]
LoadW --> MMA["WMMA计算"]
MMA --> StoreOut["写回输出"]
```

图表来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:291-306](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L291-L306)

章节来源
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:63-141](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L63-L141)

### 6) 交互式演示辅助理解
- 演示页面展示了 im2row 的冗余行如何被 A、B 两行覆盖；
- 支持拖动窗口观察数据流向，高亮显示 A、B 中的目标位置；
- 通过动画展示双重镶嵌的两步计算与合并过程。

章节来源
- [demos/convstencil_fig1_fig2_explainer_v3.html:141-187](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/demos/convstencil_fig1_fig2_explainer_v3.html#L141-L187)

## 依赖关系分析
- 理论依赖：论文精译提供数学模型、复杂度分析与优化动机；
- 实现依赖：CUDA 内核依赖 WMMA 接口、共享内存布局、常量内存权重；
- 工具依赖：Python 脚本用于生成权重矩阵、查找表与实验计划；
- 验证依赖：正确性测试与性能测量脚本确保实现与理论一致。

```mermaid
graph LR
Theory["论文精译"] --> Impl["CUDA内核实现"]
Impl --> Tools["Python工具脚本"]
Tools --> Verify["正确性与性能验证"]
Impl --> Demo["交互演示"]
Demo --> Theory
```

图表来源
- [translation/ConvStencil_中文精细翻译.md:1-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L1-L120)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:1-120](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L1-L120)
- [experiments/no-overlap-vs-dual-tessellation/README.md:43-79](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L43-L79)

章节来源
- [experiments/no-overlap-vs-dual-tessellation/README.md:43-79](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L43-L79)

## 性能考量
- 计算时间：受 WMMA 指令数量与张量核心频率影响；
- 内存带宽：共享内存与全局内存的读写比例决定瓶颈；
- 双重镶嵌提升有效利用率：从低效的单列计算提升到接近满利用；
- 查找表与脏数据填充减少分支与冲突，提高吞吐；
- 实验结果显示，在固定规模下，无重叠方案未超过双重镶嵌基线，表明数据重排与计算组织的重要性。

章节来源
- [translation/ConvStencil_中文精细翻译.md:178-222](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L178-L222)
- [experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md:1-55](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L1-L55)

## 故障排查指南
- 编译与能力门：确认 FP64 8×8×4 WMMA 可用；
- 正确性检查：小规模用例的最大绝对误差应接近机器精度；
- 性能异常：检查共享内存布局是否合理、查找表是否正确、权重矩阵是否按列构造；
- 资源限制：注意共享内存大小与块尺寸配置，避免溢出；
- 稳定性：多次运行取中位数，排除升频过渡等干扰。

章节来源
- [experiments/no-overlap-vs-dual-tessellation/README.md:17-41](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/README.md#L17-L41)
- [experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md:16-39](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/results/rtx5060-2026-08-20/REPORT.md#L16-L39)

## 结论
ConvStencil 通过将模板计算转换为张量核心友好的矩阵乘法，结合 stencil2row、双重镶嵌、查找表与脏数据填充，显著减少了数据冗余与实现开销，提升了整体吞吐。实验结果表明，在固定规模与硬件条件下，双重镶嵌优于无重叠方案，体现了数据重排与计算组织的关键作用。

## 附录
- 数学公式参考：见精译文档中的性能模型、空间节省比例与指令计数；
- 代码片段路径：权重矩阵构造、查找表生成、WMMA 调用循环；
- 演示链接：通过交互页面直观理解 im2row 冗余与 stencil2row 重排。

章节来源
- [translation/ConvStencil_中文精细翻译.md:178-222](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/translation/ConvStencil_中文精细翻译.md#L178-L222)
- [experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu:268-306](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/experiments/no-overlap-vs-dual-tessellation/src/benchmark.cu#L268-L306)
- [demos/convstencil_fig1_fig2_explainer_v3.html:141-187](https://github.com/leo-grayrat/convstencil-reading-log/blob/main/demos/convstencil_fig1_fig2_explainer_v3.html#L141-L187)