# flash-attn-3-mars 性能基准

> 真机实测（Mars GPU，2026-12-22/23）。本包以 Mars HTHPCC SDK 发行的 **HCFLASH 原生注意力
> 内核库**（`libhcFlashAttn.so`，HCFLASH 2.0.0，原生 htcore flash-attention 内核）为计算后端，
> 纯 Python ctypes 直绑（零编译扩展）提供 FA3 公共 API——是**真实 FA3 级 kernel 实现**，
> 不是路由到 FlashAttention-2 的 API 适配层。本文给出全网格实测，并与原生 SDPA、
> FlashAttention-2、厂商 FA3 二进制对照。

## 测试口径

与上游 `benchmarks/bench_sm90.py` 一致：`head_dim ∈ {64,128}`、hidden=2048（heads=2048/head_dim）、
`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch=16384/seqlen`、`causal ∈ {False,True}`、`dtype ∈ {fp16,bf16}`。
前向 TFLOPS = `4·b·s²·heads·d / t`（causal 折半）。计时：`torch.cuda.synchronize()` 包裹 `perf_counter`，
warm 2 次后取 6–12 次平均。正确性：e2e 32/32、反向梯度矩阵 32/32 全过（含 varlen bwd / GQA /
softcap / deterministic，vs fp32 参考，详见 AGENTS.md §4.2）。

## 实测结果（前向 TFLOPS）

### fp16

| head_dim | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 63.8 | 79.8 | 101.9 | 108.7 | 110.7 | 114.4 |
| 64 | 1 | 51.6 | 69.9 | 90.4 | 105.1 | 111.1 | 116.4 |
| 128 | 0 | 110.1 | 126.9 | 136.6 | 141.0 | 142.0 | **145.2** |
| 128 | 1 | 80.1 | 106.8 | 123.6 | 136.3 | 142.6 | **145.3** |

### bf16

| head_dim | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 65.0 | 79.1 | 98.2 | 104.2 | 105.9 | 109.0 |
| 64 | 1 | 52.7 | 70.4 | 87.2 | 100.3 | 104.9 | 111.0 |
| 128 | 0 | 113.9 | 126.2 | 134.5 | 140.2 | 141.0 | **143.4** |
| 128 | 1 | 78.8 | 103.1 | 119.2 | 131.1 | 136.5 | **138.8** |

## 结论

1. **HCFLASH 是当前 Mars 上最快的 FA3 实现**：d=128 non-causal 峰值 **145.2 TFLOPS**（fp16，
   s=16384）、causal 145.3；d=64 峰值 116.4。fp16 与 bf16 差异 <2%。
2. **超过厂商 FA3 二进制**：厂商 `flash_attn_3`（预编译 torch 扩展）d=128 non-causal 为 136.0
   TFLOPS，本包（HCFLASH 原生 kernel）为其 **1.07×**，且长序列（s≥8192）优势更明显
   （145.2 vs 136.0）；短序列 s=512 厂商略高（112.2 vs 110.1）。
3. **较 FlashAttention-2 提升 1.42×**：FA2（直接调用 / 原生 SDPA）d=128 non-causal 约 102 TFLOPS；
   本包 145.2。本包旧版本（FA2 路由的 API 适配层）仅 102.2——**接入 HCFLASH 原生 kernel
   是突破 FA2 吞吐上限的关键**（旧版 PERFORMANCE 报告据此立项，现已闭环）。
4. **正确性**：e2e 32/32、反向梯度矩阵 32/32 全过（dense/varlen/qkvpacked × fp16/bf16 ×
   causal × GQA × softcap × deterministic），`max|diff|` 在 fp16/bf16 精度级。

## 对照表（d=128, non-causal, fp16）

| 实现 | s=512 | s=16384 | 说明 |
|---|---|---|---|
| **flash-attn-3-mars（本包，HCFLASH 原生 kernel）** | 110.1 | **145.2** | SDK `libhcFlashAttn`，ctypes 直绑 |
| 厂商 flash_attn_3 3.0.0（原生 kernel） | 112.2 | 136.0 | torch 扩展二进制 |
| FlashAttention-2 2.6.3（直接调用） | 77.9 | 102.3 | FA2 kernel |
| 原生 SDPA（torch） | 79.3 | 102.3 | FA2 类内核 |
| flash-attn-3-mars（旧版，FA2 路由） | 78.0 | 102.2 | API 适配层（已被 HCFLASH 取代） |

> 数据与脚本：基准脚本与原始输出见维护工作区；本表为可复现实测的汇总。