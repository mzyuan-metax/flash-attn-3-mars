# flash-attn-3-mars

[English](README.md)

## 1. 概述

`flash_attn_3` 是 FlashAttention-3 公共 API 在 Mars HTHPCC（hpcc）栈上的源码实现：

1. **计算后端**：HTHPCC SDK 正式组件 HCFLASH 原生注意力内核库（`libhcFlashAttn.so`，原生 Mars GPU 内核、torch 无关 `extern "C"` API）。

2. **形态**：纯 Python 包，经 `ctypes` 直绑内核库——自身无编译扩展，不打包也不依赖任何厂商预编译二进制。

3. **契约**：保持上游签名、关键字与行为契约；新增原生反向与 `flash_attn_combine` 支持，在此平台为超出 forward-only 参照构建的超集。

> 上游 API 设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。

### 版本

| 分支 / tag | 版本 | 状态 | 特性要点 |
|---|---|---|---|
| `main` | 3.1.0 | 当前主线 | tag `v3.1.0-optimized` + 文档/测试提交；HCFLASH 后端 + combine + 反向 + 按形状双后端路由 |
| tag `v3.1.0-optimized` | 3.1.0 | 最新 Release | 按形状路由：dense/varlen 常规形状走自编译 FA2 前向内核；长序列与全部反向保留 HCFLASH |
| tag `v3.1.0` | 3.1.0 | 支持 | HCFLASH 原生内核后端 + `flash_attn_combine` + 反向（超集） |
| tag `v3.0.0-hcflash` | 3.0.0 | 支持（历史线） | HCFLASH 原生内核后端（无 combine） |
| tag `v3.0.0` | 3.0.0 | 存档 | 历史线：FA3 API 适配层路由到 FlashAttention-2 内核（用于自编译内核后端） |

> 发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，README 不含 SDK 版本号。

## 2. 特性

**支持**：

1. 全部 6 个公共函数签名、关键字、默认值与文档字符串对齐参照契约；按参数形态路由到 HCFLASH C API（`mha_fwd`、`mha_varlen_fwd`、`mha_fwd_kvcache`）。

2. dense 与 varlen 前向：MQA/GQA、causal（底右对齐）、sliding window、softcap（tanh-cap 语义）、`return_attn_probs` → `(out, lse)`、qkvpacked（5d 与 4d GQA-packed）、varlen `seqused_k` 与 `cu_seqlens_q != cu_seqlens_k`。

3. `flash_attn_with_kvcache`：paged KV（`page_table`）、`cache_batch_idx`、interleaved/non-interleaved rotary、k/v 原地追加进 cache、split-KV（`num_splits` 1..128 或 0 启发式，返回真实 fp32 accumulators）、`return_softmax_lse` 4 元组。

4. **反向传播**（dense / varlen / qkvpacked，fp16/bf16，causal、GQA、softcap、deterministic），通过 `mha_bwd` / `mha_varlen_bwd`——超出厂商参照构建（此平台 forward-only）。

5. `flash_attn_combine`（`out_partial` / `lse_partial` 归并，纯 torch 实现，上游语义）——同为超集。

6. 不支持输入的报错契约对齐（fp8 门控、`qv` 门控、rotary 无 k/v、cache_seqlens dtype、未支持入口的 `NotImplementedError` 文案）。

7. 调度提示参数（`attention_chunk`、dense/varlen `num_splits`、`pack_gqa`、`sm_margin`、`scheduler_metadata`）接受并忽略。

**不支持 / 已知限制**（完整清单与原因：[api-coverage.md](mars/reports/api-coverage.md)、[ops-coverage.md](mars/reports/ops-coverage.md)）：

1. 全架构不支持 fp8 输入（HCFLASH 内核仅支持 fp16/bf16）；不支持 fp32 注意力。

2. 不支持 `qv`（≠512 拒绝，==512 未实现）、varlen `seqused_q` 与 `get_scheduler_metadata`（C API 无入口）。

3. `with_kvcache` 的 varlen-decode 参数（`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`）与 `cache_leftpad`（C API 死参数）显式拒绝。

4. head_dim：前向 ≤512、反向 ≤256，须为 8 的倍数（内部向上对齐 32）。

5. dense/varlen 的 `num_splits` 为调度 no-op（C API 内部恒为 1；kvcache 的 `num_splits` 有效）。

## 3. 功能

核心能力：

1. 通过 FA3 公共 API 提供训练（前向+反向）与推理（kvcache decode / paged KV / split-KV）注意力。

2. 面向为 `flash_attn_3` 编写的调用方即插即用，后端无法满足的参数给出明确报错。

3. 纯 Python `py3-none-any` wheel；内核在运行时由 SDK 的 HCFLASH 库提供（`ctypes` 懒加载）。

4. `main` 按形状双后端路由：dense/varlen 常规形状走自编译 FA2 前向内核；长序列与全部反向保留 HCFLASH；`FA3_ROUTE_D64_FA2=0` 一键回退纯 HCFLASH。

5. 另提供自编译内核后端：tag `v3.0.0`（FA3 API 适配层跑在自编译 FlashAttention-2 内核上，零厂商二进制）。

**测试覆盖**（只列本项目涉及的类别；逐项数据见 [AGENTS.md](AGENTS.md) §4–§5 与 [ops/REPORT.md](mars/ops/REPORT.md)）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 5/6（83%） | [api-coverage.md](mars/reports/api-coverage.md) |
| 算子 | 20/27（74%） | [ops-coverage.md](mars/reports/ops-coverage.md) |

回归套件（一键 runner：`bash mars/tests/run_all.sh`）：e2e `32/32 PASS`、backward `32/32 PASS`、`flash_attn_combine` 与手工参考对拍 max|diff| `0.0`。

**性能 — FlashAttention-3 家族对比**（Mars GPU，fp16，上游口径：head_dim 64/128、hidden=2048、seqlen 512–16384、batch=16384/seqlen、causal 开/关共 24 形状点；预热 3 次 + 10 次取中位；两轮同轮交错）：

对比对象：

1. **`fa3-301`（本仓 Mars 开发版本）**：当前 `main`，自研 FA3 公共 API + SDK HCFLASH 原生内核，并按形状将 dense 常规形状路由到自编译 FA2 内核（`FA3_ROUTE_D64_FA2=0` 可回退纯 HCFLASH）；反向恒走 HCFLASH。

2. **`fa2-283`（FA2 Mars 开发版本）**：同伴仓 [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) 的调优主线（host dispatch/grid 调优 + 启动守卫）。

3. **FA2 原生**：厂商预编译 FlashAttention-2 wheel（外部参照基线）。

4. **FA3 原生**：厂商预编译 FlashAttention-3 二进制（仅作参照基线，非本仓依赖）。

| 实现 | 定义 | 峰值 TFLOPS | 24 点均值 | d=64 均值 | d=128 均值 |
|---|---|---|---|---|---|
| **`fa3-301`（本仓 Mars 开发版本）** | 自研 FA3 公共 API，HCFLASH + 按形状双后端路由 | **139.0** | **96.6** | **87.9** | **105.3** |
| `fa2-283`（FA2 Mars 开发版本） | 自研 FA2 2.8.3 线，host dispatch/grid 调优 | 136.3 | 97.2 | 89.4 | 105.1 |
| FA2 原生（厂商 wheel） | 厂商预编译 FA2 | **141.8** | 97.9 | 83.8 | 111.9 |
| FA3 原生（厂商二进制） | 厂商预编译 FA3 | 131.5 | 77.7 | 59.3 | 96.1 |

结论要点：

1. **`fa3-301`（本仓 Mars 开发版本）大幅领先厂商 FA3 二进制**：两轮同轮交错均值比 **1.268× / 1.415×**（d=64 优势最大，+30 TFLOPS 以上）；厂商 FA3 二进制无 host tuning/scheduler 层，d=64 严重回退，是四方最弱。

2. **与 `fa2-283` 及 FA2 原生同水平**：按形状双后端路由（d=64 全序列 + d=128 S≤4096 走自编译 FA2 前向，d=128 S≥8192 与反向保留 HCFLASH）使 d=64 均值 +17%、d=128 causal S1024 从 75→101 TFLOPS；与 `fa2-283` 基本持平（0.989× / 0.998× 于前轮三方测试），稳定领先 FA2 原生约 5%。

3. **超集能力保留**：原生反向、`flash_attn_combine`、kvcache split-KV；`FA3_ROUTE_D64_FA2=0` 可一键回退纯 HCFLASH。

完整 24 点表、归档与原始数据：[FA3_OPTIMIZATION_ARCHIVE.md](mars/reports/FA3_OPTIMIZATION_ARCHIVE.md)、[FA3_FAMILY_COMPARISON.md](mars/reports/FA3_FAMILY_COMPARISON.md)；版本演进对照：[VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md)。

![fa3-301 vs fa2-283 vs FA2/FA3 原生](mars/reports/charts/fa3_301_fourway.svg)

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上安装并验证 flash-attn-3-mars。按序执行、每步报告结果、失败即止：
1. 检测环境：Mars GPU 空闲（ht-smi），HTHPCC SDK 带 HCFLASH（ls /opt/hpcc/lib/libhcFlashAttn.so），Python 环境为 Mars 构建的 torch（python -c "import torch; print(torch.cuda.is_available())"）。
2. 下载源码：git clone https://github.com/mzyuan-metax/flash-attn-3-mars.git && cd flash-attn-3-mars
3. 构建纯 Python wheel：python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/（缺依赖时运行 bash mars/scripts/install_deps.sh）。
4. 安装：python -m pip install --no-index dist/flash_attn_3-*.whl
5. 验证与 Demo（LD_LIBRARY_PATH 需包含 /opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib）：
   bash mars/tests/run_all.sh（一键 runner，预期 ALL PASS），
   或单独运行：python mars/tests/fa3_e2e.py（预期 32/32 PASS）、
   python mars/tests/fa3_backward.py（预期 32/32 PASS）、
   python mars/samples/dense-fwd-bwd/run.py（预期 PASS）。
```

## 5. 编译

```bash
bash mars/scripts/install_deps.sh
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python -m pip install --no-index dist/flash_attn_3-*.whl
```

> 纯 Python 构建（无需编译器）。详细步骤、环境桥接与版本覆盖：[mars/QUICK_START.md](mars/QUICK_START.md)；依赖：[mars/requirements.txt](mars/requirements.txt)。

## 6. 验证

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
bash mars/tests/run_all.sh          # 一键 runner（单卡排队 + 仓库结构自检）
# 或单独运行：
python mars/tests/fa3_e2e.py
python mars/tests/fa3_backward.py
python mars/tests/fa3_error_parity.py
python mars/samples/dense-fwd-bwd/run.py
```

> 测试条件与逐项数据：[AGENTS.md](AGENTS.md) §4、[mars/QUICK_START.md](mars/QUICK_START.md) 与 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
python mars/samples/dense-fwd-bwd/run.py
# 或内联快速检查：
python - <<'EOF'
import torch
from flash_attn_3 import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
print(out.shape, lse.shape)   # torch.Size([1, 128, 8, 64]) torch.Size([1, 8, 128])
EOF
```

> Demo 案例：[mars/samples/README.md](mars/samples/README.md)；FA3 家族基准脚本：`python mars/benchmarks/bench_fa3_family.py --impl fa3_mars --out out.jsonl`（见 [mars/QUICK_START.md](mars/QUICK_START.md)）。

## 8. Requirements

**硬件**：Mars GPU（需 HTHPCC SDK 的 HCFLASH 组件）。

**软件门槛**：`HTHPCC SDK ≥ 3.10.2.6`（最低版本约束；确切构建版本见 [AGENTS.md](AGENTS.md)）；Linux；Python ≥ 3.8。

**关键依赖**（精确版本见 [mars/requirements.txt](mars/requirements.txt)；安装脚本 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 张量与运行时（`torch.cuda` 映射 `hc_runtime`） |
| einops | ≥0.7 | 张量重排 |
| packaging / ninja | — | 打包/构建辅助 |
| HCFLASH（`libhcFlashAttn.so`） | 随 HTHPCC SDK | 原生注意力内核库（out-of-band SDK 组件，不经 pip） |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | 相关仓库：FA2 内核（`v3.0.0` 自编译 API 线与 `main` 按形状路由的内核后端） |

## 9. Release 情况

1. 以 `v3.0.0`、`v3.0.0-hcflash`、`v3.1.0`、`v3.1.0-optimized`（最新）tag 发布，各附一个预编译纯 Python wheel：见 [Releases](../../releases) 页。

2. 版本性能对照：[VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md)；四方对比归档：[FA3_OPTIMIZATION_ARCHIVE.md](mars/reports/FA3_OPTIMIZATION_ARCHIVE.md)。

3. 许可与引用：[LICENSE](LICENSE)（BSD-3-Clause）。公共 API 设计基于 FlashAttention-3（Copyright (c) 2023, Tri Dao）；如用于研究请引用原始 FlashAttention 工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
