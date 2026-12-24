# FlashAttention family on Mars GPU — 5-way forward performance report

> 日期：2026-12-24。Mars GPU，fp16，上游 `bench_sm90.py` 口径（head_dim 64/128、hidden=2048、
> seqlen 512–16384、batch=16384/seqlen、causal on/off、24 形状点）。
> 全部为同机同次测量（Mars GPU，空闲卡），每点 warmup 2 + 6 次取中位，单点抖动 ±2~5 TFLOPS。
> 五个实现：
> 1. **FA2-Mars (tuned)** — 本仓 `flash-attention-mars`（dispatch 调优：fwd cfg1/table + grid gtype=4、bwd cfg1）
> 2. **Torch native SDPA** — Mars 版 torch 的 `torch.nn.functional.scaled_dot_product_attention`
> 3. **FA3-Mars (HCFLASH)** — 本仓 `flash-attn-3-mars`，HCFLASH 原生内核（ctypes 直绑 SDK `libhcFlashAttn.so`）
> 4. **FA3 vendor binary** — 厂商预编译 `flash_attn_3_cuda` 扩展（`flash_attn_3-3.0.0+mars...` 里的 257MB .so）
> 5. **Self-built FA3 (FA3 API + our FA2 kernels)** — FA3 公共 API 适配层跑在**我们自编译的 FA2 内核**上
>    （即本仓 v3.0.0 线，内核为 fa-venv 里**我们自编译的已调优 FA2 内核**，未用任何厂商二进制）；
>    证明"自实现 FA3"路线可行。

## 1. 总表（峰值 / 均值，24 形状点）

| 实现 | 峰值 TFLOPS | 均值 TFLOPS | 说明 |
|---|---|---|---|
| **FA3-Mars (HCFLASH)** | **141.1** | 100.3 | d=128 高序列段最强（causal S16384 141.1） |
| **FA2-Mars (tuned)** | 137.1 | **104.0** | 全网格均值最高；d=64 强于 FA3（95.6 vs 88.8） |
| **Torch native SDPA** | 137.2 | 100.8 | 与 FA2 同源内核；无 shape 调优 |
| **Self-built FA3 (our kernels)** | 138.1 | 100.9 | FA3 API + 自编译 FA2 内核；S512 小序列有 Python 包装开销 |
| **FA3 vendor binary** | 131.5 | 78.7 | d=64 严重回退（均值 61.1）；无 tuning layer |

**均值比（24 形状点）**：
FA2/SDPA **1.05×**（min 1.00）× · FA2/FA3-HCFLASH **1.07×**（min 0.82）·
FA2/FA3-vendor **1.44×** · FA3-HCFLASH/FA3-vendor **1.36×** · SDPA/FA3-vendor **1.38×** ·
Self-built FA3/FA3-vendor **1.28×** · Self-built FA3/FA2 **0.97×**（除 S512 外基本持平）。

**结论**：
1. **FA2-Mars 已全面超过 Torch 原生 SDPA**（均值 1.05×；24 点中 22 点 ≥1.0，最低 0.998；S512 d128 1.43×）。
2. **我们的 FA3-Mars（HCFLASH）比厂商 FA3 二进制快 36%**（均值 1.36×；23/24 点 ≥ vendor），
   d=128 峰值 141.1 vs 131.5；厂商 d=64 回退明显（61.1 vs 88.8）。
3. **自实现 FA3 路线成立**：用我们自编译的 FA2 内核承接 FA3 公共 API，均值 100.9 ≈ 厂商 FA3 二进制水平
   （1.28×），小序列 S512 因 Python API 适配层开销略低（D64 c0 71.9 vs FA2 95.7）。
4. FA2-Mars 与 FA3-Mars 均值接近（104.0 vs 100.3）：FA2 强在 d=64/小序列，FA3 强在 d=128 大序列/causal。
5. 5 个实现都在 Mars GPU 现实上限区间（~140 TFLOPS ≈ MMA 峰值 239 的 59%）。

## 2. 图

- **5 实现速度 vs 序列长度（4 panel：d64/d128 × causal 0/1）**：`charts/attn_5way_vs_seqlen.svg` / `.png`
- **峰值/均值柱状图**：`charts/attn_5way_peak_mean.svg` / `.png`

## 3. 数据表（TFLOPS，fp16）

### head_dim = 64
| causal | S | FA2-Mars (tuned) | Torch SDPA | FA3-Mars (HCFLASH) | FA3 vendor binary | Self-built FA3 | best |
|---|---|---|---|---|---|---|---|
| 0 | 512 | 95.7 | 73.9 | 62.5 | 60.0 | 71.9 | FA2-Mars (tuned) |
| 0 | 1024 | 90.0 | 89.4 | 70.3 | 55.7 | 88.4 | FA2-Mars (tuned) |
| 0 | 2048 | 100.5 | 99.2 | 92.9 | 43.6 | 99.5 | FA2-Mars (tuned) |
| 0 | 4096 | 105.6 | 105.3 | 106.9 | 43.4 | 105.4 | FA3-Mars (HCFLASH) |
| 0 | 8192 | 109.5 | 108.7 | 106.9 | 65.6 | 108.7 | FA2-Mars (tuned) |
| 0 | 16384 | 111.2 | 110.6 | 110.0 | 99.9 | 112.7 | Self-built FA3 (FA3 API + our FA2 kernels) |
| 1 | 512 | 66.8 | 46.7 | 46.9 | 31.9 | 46.0 | FA2-Mars (tuned) |
| 1 | 1024 | 68.3 | 66.3 | 56.0 | 48.4 | 66.2 | FA2-Mars (tuned) |
| 1 | 2048 | 86.0 | 85.5 | 87.4 | 57.4 | 85.0 | FA3-Mars (HCFLASH) |
| 1 | 4096 | 98.2 | 96.3 | 102.4 | 77.3 | 97.9 | FA3-Mars (HCFLASH) |
| 1 | 8192 | 105.5 | 104.9 | 110.0 | 62.1 | 104.8 | FA3-Mars (HCFLASH) |
| 1 | 16384 | 109.7 | 108.6 | 113.2 | 87.8 | 109.3 | FA3-Mars (HCFLASH) |

### head_dim = 128
| causal | S | FA2-Mars (tuned) | Torch SDPA | FA3-Mars (HCFLASH) | FA3 vendor binary | Self-built FA3 | best |
|---|---|---|---|---|---|---|---|
| 0 | 512 | 83.5 | 79.5 | 101.8 | 79.7 | 81.4 | FA3-Mars (HCFLASH) |
| 0 | 1024 | 106.3 | 105.7 | 101.0 | 102.5 | 104.8 | FA2-Mars (tuned) |
| 0 | 2048 | 122.3 | 122.3 | 119.6 | 117.7 | 121.1 | Torch native SDPA |
| 0 | 4096 | 131.2 | 130.6 | 130.8 | 125.8 | 129.8 | FA2-Mars (tuned) |
| 0 | 8192 | 136.8 | 136.1 | 136.8 | 131.1 | 135.9 | FA3-Mars (HCFLASH) |
| 0 | 16384 | 137.0 | 137.2 | 137.8 | 131.5 | 138.1 | Self-built FA3 (FA3 API + our FA2 kernels) |
| 1 | 512 | 65.6 | 53.0 | 47.7 | 39.0 | 52.1 | FA2-Mars (tuned) |
| 1 | 1024 | 78.2 | 75.5 | 74.1 | 50.0 | 76.6 | FA2-Mars (tuned) |
| 1 | 2048 | 101.4 | 100.0 | 99.0 | 70.6 | 100.3 | FA2-Mars (tuned) |
| 1 | 4096 | 119.4 | 118.5 | 119.6 | 89.8 | 118.3 | FA3-Mars (HCFLASH) |
| 1 | 8192 | 130.6 | 129.9 | 133.2 | 107.0 | 129.9 | FA3-Mars (HCFLASH) |
| 1 | 16384 | 137.1 | 136.3 | 141.1 | 111.7 | 136.7 | FA3-Mars (HCFLASH) |

## 4. 关于“参考 FA2 完全实现 FA3、自行编译，而不是厂商的 API 版本”

**结论：可行且已落地——“FA3 公共 API 完全自实现 + 我们用自编译内核”这条路已经跑通并被实测。**

1. **FA3 公共 API 已完全自实现**：`flash-attn-3-mars` 提供全部 FA3 API（`flash_attn_func` /
   `varlen` / `qkvpacked` / `with_kvcache` / `combine` / `get_scheduler_metadata` 的签名、布局、
   报错契约、causal bottom-right、softcap、window、GQA、LSE 等），不依赖厂商 wheel。
   - v3.0.0 线 = API 层 + **我们自编译的 FA2 内核**（真正"自行编译"，峰值 138.1、均值 100.9；
     S512 小序列偏低是 FA3 API 适配层的 Python 包装开销所致，如 D64 c0 71.9 vs FA2 直调 95.7）
   - v3.1.0 线 = API 层 + HCFLASH 原生内核（SDK 正式组件 `libhcFlashAttn.so`，峰值 141.1、均值 100.3）
2. **FA3 的"Hopper 级 kernel"不可达**（已有 3 轮构建证据链）：FA3 上游的优势来自 Hopper 硬件特性
   ——wgmma 异步 MMA、TMA、mbarrier 流水、cluster、PDL、FP8 MMA。Mars htcore1000 无这些单元
   （SDK 的 cute sm90 头文件也被 `CUTE_ARCH_MMA_SM90A_ENABLED` 门控关闭）。所以"参考 FA2 自写 FA3 kernel"
   最终只能落到 FA2 级执行模型 → 性能上限 ≈ FA2 级（~140 TFLOPS），也就是我们现在达到的位置。
3. **所以正确做法就是我们已经做的**：把 FA3 公共 API 做全，内核后端用当前平台最优的原生 kernel
   （自编译 FA2 内核，或 SDK 的 HCFLASH 原生 kernel），二者都已实测 ≥ 厂商 FA3 二进制。
4. **厂商 FA3 二进制是什么**：`venv-fa3/.../flash_attn_3_cuda.cpython-312-x86_64-linux-gnu.so`（257MB，
   预编译 torch 扩展，wheel `flash_attn_3-3.0.0+mars3.10.2.6torch2.13`），源码路径
   `.../hcCoreModule/FlashAttention2/csrc/flash_attn_3/`；是厂商在 FA2 代码库内做的独立 FA3 API 内核实现
   （6714 个 kernel trait 实例化，无 `hcKernelScheduler`/tuning 层，d=64 回退）。我们**不依赖它**。

## 5. 复现

- 脚本（已入仓）：`mars/benchmarks/bench4_impls.py --impl fa2|sdpa|fa3hc|fa3vendor|fa3self`。
  Python 环境选择：FA2/SDPA → 安装 `flash-attention-mars` 的 venv；FA3-HCFLASH → 安装本包的 venv；
  FA3 vendor → 安装厂商预编译 `flash_attn_3` wheel 的隔离 venv（仅作对照）；自编译 FA3 → 安装自编译 FA2 内核 + FA3 API 包
  （v3.0.0 线，不使用任何厂商二进制）。
- 原始数据（已入仓）：`mars/benchmarks/bench4_impls.jsonl`（前四实现）、`mars/benchmarks/b4_fa3self.jsonl`（自编译 FA3）。
- 图表：`charts/attn_5way_vs_seqlen.{svg,png}`、`charts/attn_5way_peak_mean.{svg,png}`。
