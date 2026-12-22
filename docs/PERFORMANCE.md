# flash-attn-3-mars 性能基准

> 真机实测（Mars GPU，2026-12-22）。本包为 **FlashAttention-3 公共 API 的纯 Python 适配层**，
> 注意力计算路由到 FlashAttention-2（hpcc 构建，`flash_attn` 2.6.3）的 kernel，**自身不含编译 kernel**。
> 因此其吞吐上限即 FA2 kernel 的吞吐；本文给出全网格实测，并与原生 SDPA、厂商 FA3 二进制对照。

## 测试口径

与上游 `benchmarks/bench_sm90.py` 一致：`head_dim ∈ {64,128}`、hidden=2048（heads=2048/head_dim）、
`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch=16384/seqlen`、`causal ∈ {False,True}`、`dtype ∈ {fp16,bf16}`。
前向 TFLOPS = `4·b·s²·heads·d / t`（causal 折半）。计时：`torch.cuda.synchronize()` 包裹 `perf_counter`，
warm 2 次后取 6–12 次平均。正确性：与 fp32 `scaled_dot_product_attention` 对拍 `max|diff|`。

## 实测结果（前向 TFLOPS）

### fp16

| head_dim | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 67.6 | 81.2 | 86.5 | 90.3 | 92.6 | 93.8 |
| 64 | 1 | 48.6 | 70.7 | 80.1 | 86.8 | 93.2 | 83.9 |
| 128 | 0 | 78.0 | 86.4 | 92.4 | 96.9 | 100.9 | 102.2 |
| 128 | 1 | 61.2 | 76.5 | 86.5 | 97.1 | 99.6 | 102.2 |

### bf16

| head_dim | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 64.0 | 80.8 | 86.4 | 90.1 | 92.4 | 93.6 |
| 64 | 1 | 46.4 | 70.5 | 79.6 | 86.8 | 93.0 | 83.4 |
| 128 | 0 | 77.8 | 86.5 | 91.8 | 94.2 | 94.7 | 95.2 |
| 128 | 1 | 60.4 | 75.5 | 84.8 | 91.5 | 92.8 | 94.6 |

## 结论

1. **性能 = FA2 水平**：本包路由到 FA2 kernel，实测与 FA2 2.6.3 直接调用逐形状一致
   （d=128 non-causal 峰值 **102.2 TFLOPS**，d=64 峰值 93.8 TFLOPS；fp16 与 bf16 差异 <3%）。
2. **正确性**：与 fp32 SDPA 对拍 `max|diff|` 在 0.0000–0.0107（fp16/bf16 精度级），causal 略高（≤0.011），符合预期。
3. **与厂商 FA3 二进制的差距**：厂商 `flash_attn_3`（预编译原生 kernel）在 d=128 non-causal 达 **136 TFLOPS**
   （本包的 1.33×）；d=64 厂商档位在中等序列长度反而低于 FA2。差距来源：厂商有真实 FA3 级 kernel
   （更深的异步流水），本包目前跑在 FA2 kernel 上。
4. **含义**：要让本包突破 FA2 吞吐上限，需要为 flash-attn-3-mars 接入真实 FA3 kernel
   （厂商 HCFLASH C API 或原生重写），而非仅 API 适配层。该工作已单独立项推进。

## 对照表（d=128, non-causal, fp16，峰值 TFLOPS）

| 实现 | s=512 | s=16384 | 说明 |
|---|---|---|---|
| flash-attn-3-mars（本包，FA2 路由） | 78.0 | 102.2 | 纯 Python 适配层 |
| FlashAttention-2 2.6.3（直接调用） | 77.9 | 102.3 | 同一 kernel |
| 原生 SDPA（torch） | 79.3 | 102.3 | 同源 FA2 类内核 |
| 厂商 flash_attn_3 3.0.0（原生 kernel） | 112.2 | **136.0** | 真实 FA3 kernel |

> 数据与脚本：基准脚本与原始输出见维护工作区；本表为可复现实测的汇总。
