# flash-attn-3-mars

## 1. 概述

`flash_attn_3` 是 FlashAttention-3 公共 API 在 Mars HTHPCC（hpcc）栈上的源码实现：
计算后端为 Mars HTHPCC SDK 发行的 **HCFLASH 原生注意力内核库**
（`libhcFlashAttn.so`，原生 Mars GPU flash-attention 内核，torch 无关的
`extern "C"` C API），经纯 Python ctypes 直绑（零编译扩展）服务 FA3 公共 API。
保持上游签名与行为契约，并已在真实 Mars GPU 上完成功能与性能验证。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（FlashAttention-3 API 设计，BSD-3-Clause）。

### 版本

| 分支 / tag | 版本 | 特性要点 |
|---|---|---|
| `main`（tag `v3.1.0`） | 3.1.0 | 当前版本线：HCFLASH 原生内核后端 + `flash_attn_combine` + 反向（超集） |
| tag `v3.0.0-hcflash` | 3.0.0 | HCFLASH 原生内核后端（无 combine） |
| tag `v3.0.0` | 3.0.0 | 历史线：FA2 路由 API 适配层（保留） |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，
> README 全文不出现 SDK 版本号。

## 2. 特性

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

**不支持 / 已知限制**（逐项清单与原因见 [mars/reports/api-coverage.md](mars/reports/api-coverage.md)、
[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)）：
- fp8 输入全架构不支持（HCFLASH 内核仅 fp16/bf16，运行时门控拒绝）；fp32 注意力不支持
- qv（head_size_v≠512 拒绝；==512 未实现）、varlen `seqused_q`、
  with_kvcache 的 varlen-decode 面（`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`）、
  `cache_leftpad`（HCFLASH C API 死参数，显式拒绝而非静默忽略）、
  `get_scheduler_metadata`（C API 无对应）
- head dim：前向 ≤512、反向 ≤256、8 的倍数（内核内部 round 32）
- dense/varlen 的 num_splits 为调度 no-op（C API 内部恒 1，与参照可观测行为一致）

## 3. 功能

核心能力：
- FA3 公共 API 的训练（fwd+bwd）与推理（kvcache decode / paged / split-KV）注意力算子
- 与参照实现逐参对齐的报错契约与调度面行为（调用方零改动切换）
- 纯 Python 分发（py3-none-any wheel），内核来自 SDK HCFLASH 库（ctypes 直绑，零编译）

**测试覆盖**（项目有什么测什么；逐项数据见 [AGENTS.md](AGENTS.md) §4/§5）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 5/6 | [api-coverage.md](mars/reports/api-coverage.md) |
| 算子 | 20/27 | [ops-coverage.md](mars/reports/ops-coverage.md) |

> 命令行参数 / 服务 API / Web 界面：不适用（纯 Python 算子库，无对应形态）。
> 不支持项与原因（硬件门控/编译器缺口/上游未实现/有意裁剪）见各清单文件。

**性能概要**（Mars GPU 真机，fp16，hidden=2048）：

**总图（跨实现峰值对比）**——所有实现的峰值 TFLOPS 一张图看清：

![attn_peak_comparison](mars/reports/charts/attn_peak_comparison.svg)

1. **本包峰值**：d=128 non-causal **145.2 TFLOPS**、causal **146.2**；d=64 峰值 116.4
2. **较 FlashAttention-2（~102 TFLOPS）约 1.42×**
3. **较厂商 FA3 二进制（136.0 TFLOPS）约 1.07×**，causal d=128 差距最大（146.2 vs 116.1）
4. **旧版 v3.0.0（FA2 路由）仅 102.2 TFLOPS** → 接入 HCFLASH 原生内核后 **+42%**（v3.0.0-hcflash/v3.1.0）
5. **正确性**：e2e 32/32、反向 32/32、combine 对拍 maxdiff 0.0

全网格数据：[mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md) ·
[mars/reports/VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md)。
更多图表：[五实现速度 vs 序列长度](mars/reports/charts/attn_5way_vs_seqlen.svg) ·
[五实现峰值/均值](mars/reports/charts/attn_5way_peak_mean.svg) ·
[前向速度 vs 序列长度](mars/reports/charts/attn_forward_vs_seqlen.svg) ·
[FA3 版本对比](mars/reports/charts/fa3_versions_comparison.svg)。
五实现对比报告：[FA2_FA3_5WAY_REPORT.md](mars/reports/FA2_FA3_5WAY_REPORT.md)。

FA4：上游 CuTeDSL 实现仅面向 Hopper/Blackwell，Mars GPU 无可运行形态；**但 Mars 已在
`mars-hctlass-dsl` 的 `fa4/` 子包中给出 FA4 公共 API 的独立 Mars kernel 实现**
（`flash_attn_4_mars`，hctlass/cute + htcc，真卡 47/47 PASS，最佳 7.79 TFLOPS），
见 [mars-hctlass-dsl fa4](https://github.com/mzyuan-metax/mars-hctlass-dsl/tree/main/fa4)；
分析与 Rust 实证见 [FA4_STANDALONE_AND_RUST_ANALYSIS.md](mars/reports/FA4_STANDALONE_AND_RUST_ANALYSIS.md)。

## 4. 提示词

安装与运行提示词（环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo），见
[mars/PROMPT.md](mars/PROMPT.md)。

> 本节不内联提示词正文；完整提示词（规范、精简）在 `mars/PROMPT.md`。

## 5. 编译

前置条件：纯 Python 包，无需编译器；任何可运行 pip 的环境可构建。
运行需已提供 torch 与 SDK 的 HCFLASH 组件（`libhcFlashAttn.so`）；
完整环境见 [AGENTS.md](AGENTS.md)。

```bash
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
python mars/tests/fa3_e2e.py          # 端到端正确性（vs fp32 精确参考）32/32
python mars/tests/fa3_backward.py     # 反向梯度矩阵（vs fp32 autograd 参考）32/32
python mars/tests/fa3_error_parity.py # 报错契约比对
```

测试条件：Mars GPU 真卡 + HTHPCC SDK（HCFLASH 组件）；测试代码同步存于 `mars/tests/`
（与根目录 `tests/` 同源，可一键复现）；逐项测试数据在 [AGENTS.md](AGENTS.md) §4，
覆盖率清单在 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
python - <<'EOF'
import torch
from flash_attn_3 import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
print(out.shape, lse.shape)   # [1,128,8,64] [1,8,128]
EOF
```

- Demo 案例：上述 dense fwd（causal + lse）；kvcache decode / split-KV / varlen 用例见
  `mars/tests/fa3_e2e.py`
- 算子性能：全网格 TFLOPS 见 [mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)；
  三版本对照见 [VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md)；
  跨实现对比（原生 SDPA / hcTriton / TileLang / FA2 / FA3）见
  [CROSS_IMPL_ATTENTION_BENCH_MARS.md](mars/reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md)
- 运行环境建法（隔离 venv 桥接 torch 环境 + SDK 环境变量）见 [AGENTS.md](AGENTS.md) §3.1

## 8. Requirements

**硬件**：Mars GPU（运行需 HTHPCC SDK 的 HCFLASH 组件）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
[AGENTS.md](AGENTS.md)）；Linux；Python ≥ 3.8。

**关键依赖**（完整精确版本见依赖文件，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 张量与运行时（torch.cuda 映射 hc_runtime） |
| einops | ≥0.7 | 张量重排工具 |
| packaging / ninja | — | 构建期工具 |
| HCFLASH（SDK 组件） | 随 HTHPCC SDK | `libhcFlashAttn.so` 内核库（out-of-band，不经 pip） |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | 相关仓库：FA2 内核库（本包 v3.0.0 历史线的路由后端） |

依赖文件：[mars/requirements.txt](mars/requirements.txt)；
安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布（`v3.0.0` / `v3.0.0-hcflash` / `v3.1.0`），预编译 wheel 见附件；
见 [Releases](../../releases) 页。
版本性能对比报告：`mars/reports/VERSIONS_PERFORMANCE.md`。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）。Public API design based on
FlashAttention-3（Copyright (c) 2023, Tri Dao）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
