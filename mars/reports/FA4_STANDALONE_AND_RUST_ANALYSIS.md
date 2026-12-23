# FA4 独立实现与 Rust 性能分析（Mars HTHPCC）

> 日期：2026-12-23。回答两个问题：
> (a) FA4 是否可不依赖 FA2、单独按 Mars 硬件特性实现？
> (b) 用 Rust 写 kernel 能否提升性能（HCFLASH / FA4 / DSL）？


## 〇、实现状态更新（2026-12-23 晚）

**已交付可运行实现**：`mars-hctlass-dsl` 仓 `fa4/` 子包（`flash_attn_4_mars`）——
FA4 公共 API（`flash_attn_func` / `varlen` / `qkvpacked` / `combine`）经 DSL codegen →
hctlass/cute → htcc 在 Mars GPU 上真实运行的独立 kernel 实现（**不路由 FA2、不调用厂商库**）。

- **正确性**：`mars/tests/test_fa4_mars.py` **47/47 PASS**（fp16/bf16 × D64/D128 ×
  causal/非 causal × 尾块 × LSE × window × softcap × GQA × 交叉注意力 × qkvpacked ×
  varlen × combine × 门禁拒绝）。
- **性能**：最佳 **7.79 TFLOPS**（B1 H8 S2048 D64 dense fp16）——正确性优先 + 基础优化
  （P→A 寄存器重解释、Q 常驻寄存器、128-bit 装载、D≤64 两级 KV 环）；距 FA2 成熟
  kernel（~102 TFLOPS）仍有差距，属当前实现阶段（非硬件上限）。
- **Rust**：已在真机实测 Rust host FFI 与 Python ctypes 调同一 C API（141.9 vs 140.8
  TFLOPS，差异 ~0.8% 噪声内）→ **Rust 不提升 kernel 性能**（`mars/reports/RUST_HOST_EVIDENCE.md`）。

下文为设计层面的原始分析（可行性与边界），实现细节见
`mars-hctlass-dsl/fa4/README.md` 与 `mars/reports/FA4_PERFORMANCE.md`。

---

## 一、FA4 能否不基于 FA2，独立按 Mars 硬件实现？

**结论：可以独立实现，但只能实现 FA2 级算法/性能；FA3/FA4 级特性硬件不可达。**

### 1.1 上游 FA4 是独立于 FA2 的实现

- FA4 在 `flash_attn/cute/` 下以 **CuTeDSL**（`nvidia-cutlass-dsl` + `quack`）重写了整个
  flash-attention：60 个 Python 文件，按架构分 SM80（cp.async + `mma.sync`）、SM90
  （wgmma + TMA + warp-specialization）、SM100/120（tcgen05/UMMA）。
- 它不调用 FA2 的 C++/CUDA kernel，是**另一套实现**（复用 FA 的算法与接口契约）。
- 架构门控：`interface.py` 校验 `compute_capability ∈ {8,9,10,11,12}`（SM80/SM90/SM100/
  SM110/SM120）。Mars GPU 上报的 capability 是 10.0（cu-bridge 呈现值、非 NVIDIA 语义），
  但底层 ISA 是 htcore（64-lane warp、原生 16×16×16 MMA、无 TMA/wgmma/tcgen05），
  与 NVIDIA SM 的 ISA 完全不同。

### 1.2 按 Mars 硬件独立实现的可行性（对齐 mars-hctlass-dsl 结论）

| 维度 | 结论 |
|---|---|
| 算法/API 面 | **可行**：FA 算法（online softmax、分块 tiling、flash fwd/bwd）与 FA2 无关，可在 Mars 上重写；`mars-hctlass-dsl` 原型已用 hctlass/cute C++  idioms 跑通 attention fwd（D=64，8/8 PASS）与 NT-GEMM（6/6 PASS） |
| 性能等级 | **FA2 级**：Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization / cluster / PDL；只能同步或寄存器预取的 FA2 类流水 |
| FA4 独有特性 | **硬件不可达**：tcgen05/UMMA、2-CTA MMA、TMA、FP8 MMA（须 htcore1600 系）、cluster 均无对应 |
| 与「路由 FA2」的区别 | 独立实现可以摆脱 FA2 kernel 的固定档位、按 Mars 特性定制 tiling/流水；但吞吐上限仍是 FA2 级（~100 TFLOPS 级），**远低于 HCFLASH 原生内核的 145 TFLOPS**（后者是厂商针对 htcore 深度优化的内核） |

### 1.3 现实建议

- **若目标是「FA4 API 兼容」**：`mars-hctlass-dsl` 是最短路径（已实现 GEMM + attention fwd 原型），
  按 DESIGN.md 路线图 P2/P3 补齐 D=128/bf16/varlen/paged-KV 即可。
- **若目标是「最高性能」**：HCFLASH 原生内核（`libhcFlashAttn.so`）当前已达 145 TFLOPS，
  自研重写（无论 FA2 式还是 FA4 式）短期难以超过；自研的价值在于**可定制**（形状特化、
  特殊 mask、融合 epilogue），而非绝对吞吐。

## 二、Rust 能否提升性能？

**结论：在 Mars HTHPCC 栈上，Rust 不能提升 kernel 性能；瓶颈是硬件指令集与内核实现，不是宿主语言。**

### 2.1 现状核实（真机/SDK 证据）

- Mars 工具链（`/opt/hpcc`）的 device 编译器是 **htcc**（基于 LLVM，`-x hpcc`），
  没有 Rust/rustc device 编译器；`which rustc cargo` 在真机为空。
- GPU kernel 的性能由 device 侧代码决定：MMA 指令（16×16×16）、shared memory 带宽/占用、
  寄存器压力、流水深度。**宿主语言（Python/C++/Rust）只影响 dispatch 开销**（微秒级），
  相对 kernel 执行时间（毫秒级）可忽略。
- 已有证据：`flash_attn_3` 用 **ctypes（纯 Python）** 直绑 HCFLASH C API，dispatch 开销
  仅 ~20–30 µs（`warm_launch_ms`），而 kernel 本身 ms 级；三种宿主实现（Python/C++/Rust）
  kernel 时间相同。
- 写 kernel 需要 LLVM 后端支持 htcore ISA；Rust 可通过 `rustc` 的 LLVM 后端生成 htcore 代码，
  但需要 (a) 目标三元组/后端补丁、(b) 内建函数（`__builtin_htc_*`、wmma）的 Rust 绑定、
  (c) 与 hctlass/cute 等价的 Rust 模板库——目前**均不存在**，工作量巨大且不改变硬件上限。

### 2.2 Rust 能带来什么（诚实评估）

| 用途 | 是否可行 | 收益 |
|---|---|---|
| 写 GPU kernel（device 代码） | 需补 LLVM 后端 + intrinsic 绑定（不存在） | 无性能收益（硬件上限相同） |
| 写宿主 dispatch / 包装层 | 可行（现有 C++/Python 已足够） | 微小（µs 级 dispatch），不改变 kernel 时间 |
| 重写 HCFLASH（若源码可得） | 无源码 + 需 LLVM 后端 | 无收益；且丢失厂商内核的深度优化 |
| 写 `mars-hctlass-dsl` 的 codegen/运行时 | 可行（宿主侧），但 DSL 已用 Python 实现且可工作 | 无性能收益 |

### 2.3 结论

- **性能瓶颈在 device 侧（ISA/内核/流水），不在宿主语言**；Rust 对 HCFLASH 或 FA4 的
  kernel 吞吐**不会带来提升**。
- 若要继续提升性能，正确方向是：更深的 device 侧优化（异步流水、寄存器双缓冲、更大 tile、
  减少同步）、或复用厂商内核（HCFLASH）；Rust 不是性能杠杆。
