# PERF — flash-attn-3-mars 性能基准与平台特性优化台账

> 规范 §6A.15：记录对照口径与真实绝对值与优化台账。GPU 泛称 Mars GPU。原始数据与脚本在 [benchmarks/](benchmarks/)。

## 1. 对照口径

| 维度 | 口径 |
|---|---|
| 网格 | 与上游一致：`head_dim ∈ {64,128}`、`hidden=2048`（`heads=2048/d`）、`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch=16384/seqlen`、`causal ∈ {False,True}`、fp16（版本对照另含 bf16） |
| 计分 | `fwd TFLOPS = 4·b·s²·heads·d / t`（causal 折半） |
| 计时 | `torch.cuda.synchronize()` + `perf_counter`，warmup 2–3 次，取 6–12 次中位/均值 |
| 环境 | Mars GPU 单卡，`LD_LIBRARY_PATH` 含 SDK 与 torch lib；进程懒加载 HCFLASH 库 |
| 噪声 | 跨轮次 ±2–5 TFLOPS；同轮交替计时（如 §3 五实现表）最具可比性 |

## 2. 本包（v3.1.0，HCFLASH 原生内核）绝对值

- **全网格峰值**（独立轮次）：fp16 d=128 non-causal **145.2 TFLOPS**（S16384）、causal **145.3**；d=64 non-causal **114.4**、causal **116.4**。
  bf16 d=128 143.4 / d=64 111.0。
- **相对历史线**：较 FA2 路由线 v3.0.0（峰值 102.2 / 93.8）提升 **+42% / +22%**；较厂商 FA3 二进制（136.0）
  高约 **7%**。三版本逐点对照见 `reports/VERSIONS_PERFORMANCE.md`（原始输出 `benchmarks/` 下 `hcflash_bench.out`、`bench_310.out`、`fa3_mars_parsed.json`）。

## 3. 五实现同机同次对比（2026-12-24，24 形状点，fp16）

| 实现 | 峰值 TFLOPS | 均值 TFLOPS | 说明 |
|---|---|---|---|
| **FA3-Mars (HCFLASH)**（本包） | **141.1** | 100.3 | 本包 HCFLASH 后端 |
| FA2-Mars (tuned) | 137.1 | **104.0** | 伴仓 FA2 dispatch/grid 调优后 |
| Torch native SDPA | 137.2 | 100.8 | `torch.nn.functional.scaled_dot_product_attention` |
| Self-built FA3（FA3 API + 自编译 FA2 内核） | 138.1 | 100.9 | v3.0.0 形态：FA3 API 跑在自编译 FA2 内核上 |
| FA3 vendor binary | 131.5 | 78.7 | 厂商预编译二进制（无 tuning 层，d=64 均值 61.1） |

- **本包 / 厂商 FA3 二进制均值比 1.36×**（23/24 点 ≥ 厂商），d=128 峰值 141.1 vs 131.5。
- 自编译 FA3（FA3 API + 自编译 FA2 内核）已达厂商二进制水平（1.28×），证明「API 自持 + 原生内核」路线成立。
- 详见 `reports/FA2_FA3_5WAY_REPORT.md`（含图表 `charts/attn_5way_vs_seqlen.svg` 等）。

## 4. 平台特性性能优化台账

| 优化项 | 依托的 Mars 平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交/tag |
|---|---|---|---|---|---|---|
| 计算后端由 FA2 路由改为 SDK HCFLASH 原生内核（ctypes 直绑 C API） | HCFLASH 针对 htcore 优化的 kernel 矩阵（hctlass 基 16×16×16 MMA） | v3.0.0 d=128 峰值 102.2 / d=64 93.8 | v3.0.0-hcflash 峰值 **145.2 / 114.4** | d=128 **+42%**、d=64 **+22%** | 安装 tag `v3.0.0`（FA2 路由线） | `9e9ad46` / tag `v3.0.0-hcflash` |
| 反向传播实装（`mha_bwd`/`mha_varlen_bwd`） | HCFLASH C API 原生反向 kernel（GQA group-reduce） | 参照实现 forward-only（NotImplementedError） | dense/varlen/qkvpacked 反向可用 | 能力超集（无额外前向开销） | 不适用（前向行为不变） | tag `v3.0.0-hcflash` |
| `flash_attn_combine` 纯 torch 实现 | torch 向量算子（logsumexp 归并） | NotImplementedError | split 归并可用 | 能力超集，内核性能不变 | 不调用该接口 | `24efcdb` / tag `v3.1.0` |

## 5. 限制与未做项（诚实记录）

- **未自研编译新 kernel**：计算内核来自 SDK 的 `libhcFlashAttn.so`（正式发行组件），非自写 device kernel；
  上游 FA3 的 Hopper kernel 因 wgmma/TMA/cluster 等 ISA 缺失不可移植（见 `docs/PORT-DIFF.md`）。
- **dense/varlen 的 `num_splits` 是调度 no-op**（C API 内部恒 1）；kvcache 路径的 split-KV 已实装且无 trap。
- **GQA/MQA 反向显存峰值略高**：C API 按 `h_q` 头写出 dk/dv，需后端 group-reduce 到 `h_k`。
- 自编译 FA3（v3.0.0 线）在 S512 小序列较 FA2 直调偏低（Python 适配层包装开销，如 D64 c0 71.9 vs 95.7）。


## 6. SDK 自带算子库基线与「基线不是上限」评估（2026-12-24 增补）

- **SDK 基线**：本包主线内核即 SDK 自带 **HCFLASH** 原生算子库（`libhcFlashAttn.so`），故 HCFLASH C API 裸调用本身即第一参照基线；
  本包 ctypes 适配层的额外开销为 Python 包装 + LSE 布局转换/GQA 反传 group-reduce，前向 dense 主路径开销在微秒级。
  外部平台原生基线对比：厂商 FA3 原生二进制均值 78.3 vs 本包 96.8（1.31×）；厂商 FA2 原生 wheel 均值 100.7。
- **基线不是上限——剩余空间评估结论**：
  - 本包前向主要受限于 HCFLASH 内核内部策略（dense/varlen `num_splits` 被强制为 1、d=64 小序列 HCFLASH 自身档位偏弱）；
  - **可继续优化的空间**：① d=64 小/中序列按形状在后端选择自编译 FA2 内核（d=64 FA2 路线实测均值 ~91 vs HCFLASH 83.9）——
    即做**按形状双后端路由表**（d=64 S 小时走自编译 FA2，其余走 HCFLASH），预期可把 d=64 均值从 83.9 提升到 ~90；
    ② Python 包装开销精简（减少重复 dtype/stride 检查与 contiguity 判断）；③ 推进上游 `torch.compile` 友好化。
  - 回退条件：路由表按 env 开关控制，出问题可一键回到纯 HCFLASH 后端（当前行为）。

## 7. 双后端形状路由优化（2026-12-25）

- 平台特性：SDK HCFLASH 的 d=64 短/中序列内核档位偏弱（S512 52.0 vs 自编译 FA2 73.5）；本仓自持两套内核后端（HCFLASH + 自编译 FA2），按形状路由无需厂商二进制。
- 优化项：`flash_attn_func` 路由 d=64、S≤4096 dense 常规形状到自编译 FA2 前向，反向保留 HCFLASH（超集契约不变）；env `FA3_ROUTE_D64_FA2=0` 回退。
- 同轮交错 A/B 收益：d=64 均值 **+16.8% / +17.3%**（两轮），整体 **1.122× / 1.044×**；e2e 32/32 + backward 32/32 PASS。
- 基线不是上限：d=128 仍由 HCFLASH 负责（峰值 136.9）；后续可继续评估 d=64 causal 长序列按形状表和 dense/varlen split-KV 落地空间。

## 8. 按形状路由表与三方对比（2026-12-25 最终）

- 路由表扩展：d=64 全序列 + d=128 S≤4096 走自编译 FA2 前向（d=128 causal S1024 从 75→101 TFLOPS），d=128 S≥8192 保留 HCFLASH；反向恒走 HCFLASH；`_fa2` 模块级缓存，`FA3_ROUTE_D64_FA2=0` 回退。
- 最终同轮交错三方 A/B（两轮）：FA3 本仓 101.16 / 96.88，FA2-283 102.01 / 97.36，FA2 原生 99.08 / 94.20 TFLOPS；FA3/283 = 0.989× / 0.998×（基本持平），FA3/native = 1.044× / 1.056×（+5%）。
- 基线不是上限：剩余 ~1–2% 差距来自 Python ctypes/参数构造开销，后续可考虑把路由表与参数打包下沉到 C 扩展；特性面（原生反向、combine、kvcache split-KV）仍为超集。

## 9. 归档与四方对比（2026-12-25）

- 命名：`fa3-301`（本仓 Mars 开发版本）/ `fa2-283`（FA2 Mars 开发版本）/ `fa2 native` / `fa3 native`（厂商预编译参照）。
- 两轮同轮交错均值：fa3-301 92.06/101.09、fa2-283 97.20/97.25、fa2 native 98.36/97.43、fa3 native 77.81/77.58 TFLOPS；fa3-301 / fa3-native = 1.268× / 1.415×。
- 归档：`mars/reports/FA3_OPTIMIZATION_ARCHIVE.md`；图表 `charts/fa3_301_fourway.{svg,png}`；下一步评估 dense/varlen split-KV 与 C 扩展下沉以消除剩余 ~1% Python 开销。

## 10. 热路径剖析与 varlen 路由（2026-12-25）

- 热路径：dense 路由 0.6716 ms vs FA2 直调 0.6717 ms，Python 开销 ≈0；与 fa2-283 的 ~1% 差距属测量噪声/形状分布，非 Python 层。
- varlen 路由：d=64 全序列、d=128 S≤2048 前向走自编译 FA2 varlen（D64 c0 S512 55.6→72.2，+30%），d=128 S≥4096 保留 HCFLASH；反向恒走 HCFLASH `mha_varlen_bwd`；LSE 一致 4.8e-7，e2e/backward 各 32/32 PASS。
