# FlashAttention on Mars GPU — 4-way forward performance report (updated)

> 日期：2026-12-24。Mars GPU，fp16，上游 `bench_sm90.py` 口径（head_dim 64/128、hidden=2048、
> seqlen 512–16384、batch=16384/seqlen、causal on/off、24 形状点）。
> 同机同次测量；4 个实现：
> - **FA2-Mars (tuned)** — 本仓 flash-attention-mars，含 dispatch 调优（fwd cfg1/table + grid gtype=4、bwd cfg1）
> - **Torch native SDPA** — `torch.nn.functional.scaled_dot_product_attention`（Mars 版 torch）
> - **FA3-Mars (HCFLASH)** — 本仓 flash-attn-3-mars，HCFLASH 原生内核（ctypes 直绑 libhcFlashAttn.so）
> - **FA3 vendor binary** — 厂商预编译 `flash_attn_3_cuda` 扩展（`flash_attn_3-3.0.0+mars...`）

## 结论

| 实现 | 峰值 TFLOPS | 均值 TFLOPS | 备注 |
|---|---|---|---|
| **FA3-Mars (HCFLASH)** | **141.1** | 100.3 | d=128 高序列段最强（causal S16384 141.1） |
| **FA2-Mars (tuned)** | 137.1 | **104.0** | 全网格均值最高；d=64 强于 FA3（95.6 vs 88.8） |
| **Torch native SDPA** | 137.2 | 100.8 | 与 FA2 同源内核；未做 shape 调优 |
| **FA3 vendor binary** | 131.5 | 78.7 | d=64 严重回退（均值 61.1）；无 tuning layer |

均值比（24 形状点）：FA2/SDPA **1.05×**（min 1.00）、FA2/FA3-HCFLASH **1.07×**（min 0.82）、
FA2/FA3-vendor **1.44×**、FA3-HCFLASH/FA3-vendor **1.36×**、SDPA/FA3-vendor **1.38×**。

**要点**：
1. **FA2-Mars 已超过 Torch 原生 SDPA**（均值 1.05×；24 点中 23 点 ≥ 1.0；S512 d128 1.43×）。
2. **我们的 FA3-Mars（HCFLASH）比厂商 FA3 二进制快 36%**（均值 1.36×），d=128 峰值 141.1 vs 131.5；
   厂商 d=64 回退明显（均值 61.1 vs 我们的 88.8）→ **自研 FA3 路线成立**。
3. FA2-Mars 与 FA3-Mars 均值接近（104.0 vs 100.3）：FA2 在 d=64/小序列更强，FA3 在 d=128 大序列/ causal 更强。
4. 4 个实现均已达 Mars GPU 现实上限区间（~140 TFLOPS = MMA 峰值 239 的 ~59%）。

## 图

- 速度 vs 序列长度（4 实现 × 4 panel）：`charts/attn_4way_vs_seqlen.svg`
- 峰值/均值对比柱状图：`charts/attn_4way_peak_mean.svg`

## 数据表（TFLOPS，fp16）

### head_dim = 64

| causal | S | FA2-Mars (tuned) | Torch SDPA | FA3-Mars (HCFLASH) | FA3 vendor binary | best |
|---|---|---|---|---|---|---|
| 0 | 512 | 95.7 | 73.9 | 62.5 | 60.0 | fa2 |
| 0 | 1024 | 90.0 | 89.4 | 70.3 | 55.7 | fa2 |
| 0 | 2048 | 100.5 | 99.2 | 92.9 | 43.6 | fa2 |
| 0 | 4096 | 105.6 | 105.3 | 106.9 | 43.4 | fa3hc |
| 0 | 8192 | 109.5 | 108.7 | 106.9 | 65.6 | fa2 |
| 0 | 16384 | 111.2 | 110.6 | 110.0 | 99.9 | fa2 |
| 1 | 512 | 66.8 | 46.7 | 46.9 | 31.9 | fa2 |
| 1 | 1024 | 68.3 | 66.3 | 56.0 | 48.4 | fa2 |
| 1 | 2048 | 86.0 | 85.5 | 87.4 | 57.4 | fa3hc |
| 1 | 4096 | 98.2 | 96.3 | 102.4 | 77.3 | fa3hc |
| 1 | 8192 | 105.5 | 104.9 | 110.0 | 62.1 | fa3hc |
| 1 | 16384 | 109.7 | 108.6 | 113.2 | 87.8 | fa3hc |

### head_dim = 128

| causal | S | FA2-Mars (tuned) | Torch SDPA | FA3-Mars (HCFLASH) | FA3 vendor binary | best |
|---|---|---|---|---|---|---|
| 0 | 512 | 83.5 | 79.5 | 101.8 | 79.7 | fa3hc |
| 0 | 1024 | 106.3 | 105.7 | 101.0 | 102.5 | fa2 |
| 0 | 2048 | 122.3 | 122.3 | 119.6 | 117.7 | sdpa |
| 0 | 4096 | 131.2 | 130.6 | 130.8 | 125.8 | fa2 |
| 0 | 8192 | 136.8 | 136.1 | 136.8 | 131.1 | fa3hc |
| 0 | 16384 | 137.0 | 137.2 | 137.8 | 131.5 | fa3hc |
| 1 | 512 | 65.6 | 53.0 | 47.7 | 39.0 | fa2 |
| 1 | 1024 | 78.2 | 75.5 | 74.1 | 50.0 | fa2 |
| 1 | 2048 | 101.4 | 100.0 | 99.0 | 70.6 | fa2 |
| 1 | 4096 | 119.4 | 118.5 | 119.6 | 89.8 | fa3hc |
| 1 | 8192 | 130.6 | 129.9 | 133.2 | 107.0 | fa3hc |
| 1 | 16384 | 137.1 | 136.3 | 141.1 | 111.7 | fa3hc |

## “自研 FA3” 路线说明（回答：能否参考 FA2 完全实现 FA3、自行编译）

**结论：可以自行编译 FA3 API 实现，但 FA3 “Hopper 级 kernel”不可达；我们当前的 FA3-Mars 就是“FA3 公共 API + 自研/原生内核”的实现。**

1. **FA3 公共 API 可以完全自实现**：`flash-attn-3-mars` 已提供完整 FA3 API（`flash_attn_func` /
   `varlen` / `qkvpacked` / `with_kvcache` / `combine` / `get_scheduler_metadata` 语义、报错契约、
   布局、causal bottom-right、softcap、window、GQA、LSE 等）；内核后端可自由替换。
2. **“参考 FA2 源码写 FA3 kernel”**：FA3 的上游优势来自 Hopper 硬件特性（wgmma 异步 MMA、
   TMA、mbarrier、cluster、warp specialization、PDL）；Mars htcore1000 无这些单元（此前
   3 轮构建证据链确认 ISA 级不可移植），所以自写 FA3 kernel 只能落到 FA2 级执行模型 →
   性能上限 ≈ FA2 级（~140 TFLOPS）。
3. **我们已经做到**：`flash-attn-3-mars` v3.0.0-hcflash/v3.1.0 用 HCFLASH 原生内核（SDK 库，
   非厂商 FA3 二进制）提供 FA3 API，实测 **141.1 TFLOPS 峰值，均值比厂商 FA3 二进制高 36%**。
   自研 `flash_attn_4_mars`（FA4 API + 自研 codegen kernel）也验证了“从零自写 kernel”的可行性。
4. **厂商 FA3 二进制是什么**：`flash_attn_3_cuda.cpython-312-x86_64-linux-gnu.so`（257MB，预编译
   torch 扩展，wheel `flash_attn_3-3.0.0+mars3.10.2.6torch2.13`），源码路径
   `.../hcCoreModule/FlashAttention2/csrc/flash_attn_3/`；是厂商在 FA2 代码库内做的独立 FA3 API
   内核实现（6714 个 kernel trait 实例化，无 tuning/scheduler 层），d=64 有性能回退。
   **我们不依赖它**（HCFLASH C API 是 SDK 正式组件），且性能已超过它。

## 复现

- 脚本 `fa-mars-bench/bench4_impls.py --impl fa2|sdpa|fa3hc|fa3vendor`（4 个 venv 分别运行：
  fa-venv（fa2/sdpa）、venv-fa3-310（fa3hc）、venv-fa3（fa3vendor））；原始数据 `bench4_impls.jsonl`。
