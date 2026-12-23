# flash-attn-3-mars

## 概述

flash_attn_3 是 FlashAttention-3 公共 API 在 Mars HTHPCC（hpcc）栈上的源码实现：
计算后端为 Mars HTHPCC SDK 发行的 **HCFLASH 原生注意力内核库**
（`libhcFlashAttn.so`，HCFLASH 2.0.0，原生 Mars GPU flash-attention
内核，torch 无关的 `extern "C"` C API），经纯 Python ctypes 直绑（零编译扩展）
服务 FA3 公共 API。保持上游签名与行为契约，并已在真实 Mars GPU 上完成功能验证。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（FlashAttention-3 API 设计，BSD-3-Clause）。
> **Mars 版本**：`flash-attn-33.1.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 6 个公共函数签名/关键字/默认值/文档字符串与参照契约逐参对齐；按参数形态路由到
  HCFLASH C API 的 dense / varlen / kvcache 三个入口（`mha_fwd` / `mha_varlen_fwd` /
  `mha_fwd_kvcache`）
- dense 与 varlen 前向：MQA/GQA、causal（底右对齐）、sliding window、softcap
  （tanh-cap）、`return_attn_probs` → `(out, lse)`、qkvpacked（5d / 4d-GQA-packed）、
  varlen `seqused_k`、cu_seqlens_q ≠ cu_seqlens_k
- `flash_attn_with_kvcache`：paged（`page_table`）、`cache_batch_idx`、
  interleaved 与 non-interleaved rotary（需 k/v）、k/v 原地更新并参与注意力、
  **split-KV（num_splits 1..128，0=启发式；fp32 accumulator 真实返回）**、
  `return_softmax_lse` 4 元组、int→int32 `cache_seqlens` 转换
- **反向传播**（dense / varlen / qkvpacked × fp16/bf16 × causal × GQA × softcap ×
  deterministic）——HCFLASH `mha_bwd`/`mha_varlen_bwd`（参照实现在此平台为
  forward-only，本包为超集）
- `flash_attn_combine`：`out_partial`/`lse_partial` 的 split 归并（纯 torch 实现，
  遵循上游语义：logsumexp + 按 lse 归一化加权）
- 报错契约逐字对齐（fp8 门控、qv 门控、rotary-无-kv、int64 cache_seqlens、
  combine/scheduler 的 NotImplementedError 文案）；调度面参数（attention_chunk/
  num_splits(dense,varlen)/pack_gqa/sm_margin/scheduler_metadata）接受并忽略
  （与参照实测行为一致）

**不支持 / 已知限制**：
- fp8 输入全架构不支持（HCFLASH 内核仅 fp16/bf16，运行时门控拒绝）
- qv（head_size_v≠512 拒绝；==512 未实现）、varlen `seqused_q`、
  with_kvcache 的 varlen-decode 面（`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`）、
  `cache_leftpad`（HCFLASH C API 死参数，显式拒绝而非静默忽略）、
  `flash_attn_combine`、`get_scheduler_metadata`（C API 无对应）
- head dim：前向 ≤512、反向 ≤256、8 的倍数（内核内部 round 32）；不支持 fp32 注意力
- dense/varlen 的 num_splits 为调度 no-op（C API 内部恒 1，与参照可观测行为一致）

## 编译

前置条件：纯 Python 包，无需编译器；任何可运行 pip 的环境可构建。
运行需已提供 torch 与 SDK 的 HCFLASH 组件（`libhcFlashAttn.so`，hcflashattn 包）；
完整环境见 AGENTS.md。

```bash
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python -m pip install --no-index dist/flash_attn_3-*.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tests/fa3_e2e.py          # 端到端正确性（vs fp32 精确参考）
python tests/fa3_backward.py     # 反向梯度矩阵（vs fp32 autograd 参考）
python tests/fa3_error_parity.py # 报错契约比对
```

测试条件：Mars GPU 真卡；逐项测试数据与参照对比在 [AGENTS.md](AGENTS.md)。

## 运行

运行环境建法（隔离 venv 桥接 torch 环境 + SDK 环境变量）见 [AGENTS.md](AGENTS.md)；
部署、Demo、模型与算子性能信息见 AGENTS.md。

性能与对比报告（`mars/reports/`）：
- `VERSIONS_PERFORMANCE.md`：v3.0.0 / v3.0.0-hcflash / v3.1.0 三版本全网格对比
- `FA4_STANDALONE_AND_RUST_ANALYSIS.md`：FA4 独立实现与 Rust 性能分析

跨实现前向对比（原生 SDPA / hcTriton / TileLang / FA2 2.6.3 / FA2 2.8.3 / FA3 HCFLASH / FA3 厂商）
与 FA2 2.8.3 反向缺陷 A/B 见 `docs/CROSS_IMPL_ATTENTION_BENCH_MARS.md`（flash-attention-mars 仓）。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
版本性能对比报告：`mars/reports/VERSIONS_PERFORMANCE.md`（v3.0.0 / v3.0.0-hcflash / v3.1.0 三者全网格对照）。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）。Public API design based on
FlashAttention-3（Copyright (c) 2023, Tri Dao）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.