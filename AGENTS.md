# AGENTS.md — flash_attn_3 (HPCC/Mars implementation)

> 面向 AI agent 与开发者：本仓库是什么、架构设计决策、如何构建、真卡验证数据、
> API 对齐/缺口清单与已知限制。本文件不含任何禁串与凭据。

## 1. 仓库概述

- **项目**：`flash_attn_3` —— FlashAttention-3 公共 API 的 Mars HTHPCC 栈源码实现。
- **版本线**：v3.0.0（旧 FA2 路由，保留）/ v3.0.0-hcflash（HCFLASH 后端）/ v3.1.0（+combine）/
  v3.1.0-optimized（按形状双后端路由优化迭代，最新 release tag；main=该 tag+文档/测试提交）。
  版本性能对比见 `mars/reports/VERSIONS_PERFORMANCE.md`。
- **Mars 版本**：`flash-attn-33.1.0-hpcc3.10.2.6`。
- **定位**：**真实内核实现**。计算后端为 Mars HTHPCC SDK 发行的 **HCFLASH 原生内核库**
  （`libhcFlashAttn.so`，HCFLASH 2.0.0，原生 htcore1000/htcore1500 flash-attention 内核，
  torch 无关的 `extern "C"` C API），经 **ctypes 直绑**（零编译）服务 FA3 公共 API。
  不是厂商二进制重打包，也不路由到 FlashAttention-2。
- **形态**：纯 Python 包（无自有编译扩展），`py3-none-any` wheel；
  版本线 `3.1.0+mars<SDK 版本>torch<torch 版本>`（对齐厂商 wheel 命名）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore1000（Mars GPU；htcore1500 内核同在库内）。
- **forward + backward**：HCFLASH C API 提供 `mha_bwd`/`mha_varlen_bwd`，本包实装反向
  （厂商 wheel 在此平台为 forward-only——本包为**超集**，见 §2.2-2）。
  `flash_attn_combine` 为纯 torch 实现（遵循上游 combine 语义）；
  `get_scheduler_metadata` 仍抛 `NotImplementedError`（C API 无对应）。

## 2. 架构设计

```
flash_attn_3/                      ← 本包（纯 Python）
  __init__.py                      ← __version__="3.1.0" + re-export 6 函数
  flash_attn_interface.py          ← 公共函数 + autograd Function + 路由 + 门控
  _hcflash.py                      ← HCFLASH C API ctypes 绑定（库加载/Tensor 封装/
                                       状态检查/lse 布局转换/head-dim padding/GQA reduce）
flash_attn_interface.py            ← 顶层 re-export shim（与厂商包结构一致）
        │
        ▼ 运行时依赖（out-of-band，SDK 组件）
libhcFlashAttn.so (HCFLASH 2.0.0)  ← SDK hcflashattn 包（/opt/hpcc/lib/）
  mha_fwd / mha_varlen_fwd / mha_fwd_kvcache / mha_bwd / mha_varlen_bwd
  （原生 htcore1000/1500 内核，hctlass 基 MMA，fp32 累加）
```

### 2.1 路由（`_flash_attn_forward` 内部）

| 条件 | 路由 | C API 入口 |
| --- | --- | --- |
| `cu_seqlens_q` 非空 | varlen | `mha_varlen_fwd`（含 `seqused_k`） |
| `k_new`/`v_new`/`page_table`/`kv_batch_idx`/`rotary_*` 任一非空，或（dense 且 `seqused_k` 非空） | kvcache | `mha_fwd_kvcache`（含 append/paged/batch_idx/rotary/split-KV） |
| 其余 | dense | `mha_fwd` |

qkvpacked：5 维 `[B,S,3,H,D]` unbind、4 维 GQA-packed 按 `num_heads_q` split，之后与 dense 同路。
反向：`_flash_attn_backward` → `mha_bwd`（dense/qkvpacked）/ `mha_varlen_bwd`（varlen）。

### 2.2 设计决策（含理由）

1. **镜像厂商文件结构**：公共函数签名/关键字名/文档字符串/返回契约、autograd
   Function 类名与 ctx 字段、私有 helper（`_flash_attn_forward` 34 参形态）全部
   与厂商 `flash_attn_3/flash_attn_interface.py` 对齐——任何按厂商 API 编写的
   调用方零改动切换；两文件可逐行 diff 审计。
2. **反向为超集能力**：`mha_bwd`/`mha_varlen_bwd` 真卡验证通过（fp16/bf16 × causal ×
   MHA/GQA × softcap × deterministic × varlen × qkvpacked，vs fp32 autograd 参考
   maxdiff ≤ 4e-3）。厂商 wheel 在此平台 forward-only（NotImplementedError 文案），
   本包实装——**有意超集**，调用方无感知（forward 行为不变）。varlen 反向 + `seqused_k`
   不支持（C API 无此参数）→ 显式 NotImplementedError。GQA/MQA 反向的 dk/dv 按 h_q 头
   写出，后端内做 group-reduce（C API 契约要求调用方 reduce）。
3. **fp8 门控**：q/k/v 任一为 `float8_e4m3fn`/`float8_e5m2` →
   `RuntimeError("only htcore1600 series support fp8 attention")`（厂商同文案）。
   HCFLASH 内核仅 fp16/bf16。fp16/bf16 + descale → 接受并忽略（厂商同行为）。
4. **qv 门控**：`qv.shape[-1] != 512` → `RuntimeError("q_v is only supported for head_size_v == 512")`
   （厂商同文案）；`== 512` → NotImplementedError（HCFLASH C API 无 qv 参数，
   d_q==d_v 硬校验）。
5. **调度面透传**：`attention_chunk`/`num_splits`(dense/varlen)/`pack_gqa`/`sm_margin`/
   `scheduler_metadata` 接受并忽略（HCFLASH dense/varlen 内部恒 num_splits=1；
   厂商实测输出逐位不变——纯调度提示）。**with_kvcache 的 `num_splits` 例外：实装**
   （1..128；0 → `compute_num_splits` 启发式；>1 时分配 fp32 accum 并返回真实部分和）。
6. **kvcache split-KV 实装**：HCFLASH splitkv 内核在 htcore1000 **无硬件 trap**
   （与 FA2 端 `flash_fwd_splitkv_kernel` 的 ATU trap 缺陷不同——旧版因此强制
   num_splits=1）。append/cache_batch_idx/paged 路径 C API 自动走 split kernel
   （num_splits=1 亦正常）。`return_softmax_lse=True` 的 4 元组中 accum 项在
   num_splits>1 时为真实 fp32 部分和 `[ns,B,H,Sq]` / `[ns,B,H,Sq,d_rounded]`。
7. **kvcache k/v append 按文档语义**：k_new/v_new 原地写入 cache[cache_seqlens:]
   并参与注意力（真卡实证：写入区域 diff=0.0、其余区域 diff=0.0、输出对齐 fp32 参考）。
   厂商 wheel 实测忽略 k/v（其缺陷）——依赖该缺陷行为的调用方会看到差异，有意纠正。
8. **`seqused_q` / with_kvcache varlen-decode 面拒绝**：HCFLASH C API 无对应参数
   （厂商版该路径亦损坏：seqused_q 静默 NaN / cu_seqlens_q 校验崩溃）→ 显式
   NotImplementedError（比静默错误安全）。
9. **`cache_leftpad` 拒绝**：HCFLASH C API 的 `params.leftpad_k` 恒为 nullptr
   （`set_fwd_kvcache_parameters` 不读 extend 参数的 leftpad——死参数），传入会被
   静默忽略 → 显式 NotImplementedError（拒绝优于静默错误）。
10. **`cache_seqlens` dtype 门控**：非 int32 tensor →
    `RuntimeError("seqused_k must have dtype int32")`（厂商同文案）；int 标量自动转
    `(batch,)` int32 tensor（厂商同逻辑）。rotary 无 k/v →
    `RuntimeError("If rotary cos/sin are provided, new key / value to be appended to KV cache must also be provided")`
    （厂商同文案）。
11. **causal 语义**：底右对齐（bottom-right）——HCFLASH 内核语义，Sq≠Sk 全矩阵探针确认。
    注意 torch SDPA 的 `is_causal` 在本 torch 版本为顶左对齐，写测试参考时勿混用。
12. **head-dim padding**：C API 要求 head_dim 为 8 的倍数——后端对 D%8!=0 的 q/k/v/out
    零填充至 8 倍数再切回（数学中性：pad 维对 QK 点积与输出贡献为 0）；内核内部再
    round 到 32（224→256）。fwd 支持 D≤512、bwd D≤256（C API 校验）；实证档位
    {32,64,80,96,128,192,256}。
13. **varlen lse 布局转换**：内核写 `[B,H,max_seqlen_q]`（步长=max_seqlen_q，实证），
    后端 gather 为 FA3 契约 `[H,total_q]`；反向时 scatter 回内核布局。
14. **softcap 正确性**：HCFLASH 内核路径 softcap = tanh(qk*scale/cap)*cap（真卡 vs
    tanh-cap 参考 9.9e-4）。厂商 wheel 的 softcap 输出损坏（绑定层问题）——本包与
    文档语义对齐，与厂商 wheel 输出不同且更正确。
15. **库加载**：`HCFLASH_LIB` env → `LD_LIBRARY_PATH` 搜索 → `/opt/hpcc/lib{,64}/libhcFlashAttn.so`；
    缺失时首次调用抛带说明的 ImportError（**不静默降级 FA2**——避免"以为在用 FA3
    内核实际是 FA2"的误导）。Tensor/extend-param 的分配释放全在 .so 内
    （make_tensorNd/release_tensor、libc malloc/release_extend_param），ctypes 直绑内存安全。
16. **上游 hopper 线源码不作移植对象**：上游 FA3 hopper 实现深绑 SM90 ISA
    （wgmma/TMA/cluster 等），htcore1000 ISA 级不可移植（3 轮构建尝试证据链完整，
    见维护者缺口分析记录）。真实内核需求由 SDK HCFLASH 满足。

## 3. 构建

纯 Python 包，**无需编译器**：

```bash
cd flash-attn3-mars
# 版本线：默认 3.1.0+mars3.10.2.6torch2.13
# 可覆盖：FA3_WHEEL_VERSION 整体，或 MARS_HPCC_VERSION / FA3_TORCH_VERSION 分量
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
```

`install_requires`（torch/einops/packaging/ninja）对齐厂商 METADATA；
**libhcFlashAttn.so（SDK hcflashattn 组件）是运行时必需依赖**，属目标栈 out-of-band
组件，故意不写入 install_requires（离线 `--no-index` 可装性优先）；缺失时首次调用抛
带说明的 ImportError。

### 3.1 目标环境（真卡机离线环境建法）

```bash
# 1) 已有 torch 的 venv（下称 $FA_VENV；HCFLASH 不依赖 flash_attn/FA2）
# 2) 建隔离 venv（--system-site-packages 实际指向 base conda，需 .pth 桥接 $FA_VENV）
$FA_VENV/bin/python -m venv --system-site-packages ~/venv-fa3-hcflash
echo "$FA_VENV/lib/python3.12/site-packages" \
  > ~/venv-fa3-hcflash/lib/python3.12/site-packages/_fa_venv_base.pth
# 3) 装 wheel
~/venv-fa3-hcflash/bin/python -m pip install --no-index ~/fa3-kernel-port/flash-attn3-mars/dist/flash_attn_3-*.whl
# 4) 运行环境（torch 依赖 libmpi.so.40；HCFLASH 依赖 SDK 运行时库）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
CUDA_VISIBLE_DEVICES=0 ~/venv-fa3-hcflash/bin/python -c "import flash_attn_3"
```

## 4. 真卡验证数据（Mars GPU / htcore1000，SDK 3.10.2.6）

### 4.1 ctypes 探针矩阵（接线前直接 C API 验证，2026-12-22）

ctypes 探针脚本（维护工作区，vs fp32 精确参考：
einsum 精确 softmax、底右 causal、GQA 头展开、tanh-cap softcap）：

| 用例族 | max\|diff\| |
| --- | --- |
| dense fp16 D64/D128 fwd / causal | 2.4e-4 ~ 1.1e-3 |
| dense bf16 D64/D128 causal | 7.7e-3 ~ 9.0e-3 |
| dense lse（全部用例） | ≤9.5e-7 |
| GQA（Hq8/Hk2）causal / MQA | 1.0e-3 / e2e 覆盖 |
| softcap=30（tanh-cap 参考） | 9.9e-4 |
| sliding window (16,0) | 9.6e-4 |
| varlen plain/causal/seqused（lens=[300,212]） | 3.6e-4 ~ 8.8e-4 |
| varlen cu_q≠cu_k（[300,212]q vs [400,256]k） | 2.6e-4 |
| kvcache plain/paged/batch_idx/append/rotary(双模式)/causal | 8.0e-5 ~ 3.0e-4 |
| kvcache split-KV num_splits=4（seqlen_k=4096） | 3.0e-5（**htcore1000 无 trap**） |
| kvcache append 原地更新 | 写入区 diff=0.0、其余区 diff=0.0 |
| head dims 32/80/96/128/192/256 causal | 5.8e-4 ~ 1.1e-3 |
| dense Sq256/Sk512 causal（底右确认） | 1.4e-4 ~ 1.7e-4 |
| backward dense fp16/bf16 causal0/1（vs fp32 autograd） | 3.9e-4 ~ 4.4e-3 |
| backward GQA（group-reduce 后） | ≤9.7e-4 |
| backward varlen | 4.5e-4 ~ 1.0e-3 |

### 4.2 包级 e2e + 反向（真卡，2026-12-22/23）

- `tests/fa3_e2e.py`：**32/32 PASS** —— dense fp16/bf16 fwd/causal、lse、MQA/GQA、
  varlen（plain/causal/seqused_k）、qkvpacked（5d / 4d-GQA-packed）、softcap（tanh-cap，
  与厂商损坏路径有意不同、本包更正确）、window、kvcache（decode/paged/batch_idx/causal/
  append 原地更新 diff=0.0/lse 4 元组/rotary 双模式）、return_attn_probs 契约、fp8 门控、
  调度面 no-op。`max|diff|` 在 fp16/bf16 精度级（≤9e-3）。
- `tests/fa3_backward.py`：**32/32 PASS** —— dense/varlen/qkvpacked × fp16/bf16 × causal ×
  GQA × softcap × deterministic 的 dq/dk/dv 梯度矩阵（vs fp32 autograd 参考）；
  **varlen bwd（含 `[8192]` 段）与 causal varlen bwd 全部通过**（dq/dk/dv ≤1.8e-3），
  seqused_k varlen bwd 正确拒绝（NotImplementedError）。
- 厂商交叉对比：`tests/fa3_error_parity.py`（报错契约）+ 厂商 venv-fa3 `fa3_e2e.py --compare`
  逐项比对；softcap / kvcache-append / rotary 三族与厂商已知损坏路径存在**有意差异**（本包对齐
  文档语义、更正确），其余逐位/精度级一致。

### 4.3 性能基准（全网格）

HCFLASH 原生 kernel 全网格（head_dim 64/128、hidden 2048、seqlen 512–16384、causal 开/关、
fp16/bf16）实测：**d=128 non-causal 峰值 145.2 TFLOPS**（fp16，s=16384）、causal 145.3；
d=64 峰值 116.4。较 FA2（~102）**1.42×**、较厂商 FA3 二进制（136.0）**1.07×**。
完整表格与对照见 `mars/reports/PERFORMANCE.md`；三版本（v3.0.0/v3.0.0-hcflash/v3.1.0）对照见
`mars/reports/VERSIONS_PERFORMANCE.md`；跨实现对比与 FA2 2.8.3 A/B 见
`mars/reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md`；FA4 独立实现与 Rust 分析见
`mars/reports/FA4_STANDALONE_AND_RUST_ANALYSIS.md`；分析图表（SVG）见
`mars/reports/charts/`（attn_forward_vs_seqlen / attn_peak_comparison /
fa3_versions_comparison）。

## 5. API 对齐 / 缺口清单

### 5.1 完整对齐（真卡验证）

- 6 个公共函数签名/关键字/默认值/文档字符串；`__init__` re-export；顶层 shim
- 布局 `[B,S,H,D]`；MQA/GQA（Hq % Hk == 0）；causal 底右对齐；sliding window；
  softcap（tanh-cap）；softmax_scale 默认 `(headdim_q+headdim_qv)**-0.5`
- `return_attn_probs` → `(out, lse)`；dense lse `[B,H,S]`、varlen lse `[H,total]`
- qkvpacked 5d + 4d GQA-packed（`num_heads_q`）
- varlen `seqused_k`；varlen cu_q≠cu_k
- with_kvcache：paged（`page_table`→C `block_table`）、`cache_batch_idx`、
  rotary（interleaved + 非 interleaved，需 k/v——厂商同规则同文案）、
  `return_softmax_lse` 4 元组（num_splits>1 时真实 accum）、int→int32 cache_seqlens 转换、
  k/v append 原地更新 + 参与注意力、**num_splits 实装（1..128 + 0 启发式）**
- **backward（dense/varlen/qkvpacked × fp16/bf16 × causal × GQA × softcap × deterministic）**
- fp8 门控文案、qv 门控文案、scheduler NotImplementedError 文案
- **`flash_attn_combine`**（v3.1.0 新增）：纯 torch 实现，遵循上游 combine 语义
  （`logsumexp(lse_partial)` + `exp(lse_s - lse)` 加权求和），支持 dense/varlen 布局
- 调度面（attention_chunk/num_splits(dense,varlen)/pack_gqa/sm_margin/scheduler_metadata）
  接受+忽略（厂商实测无操作）

### 5.2 缺口 / 有意差异（均文档化）

| 项 | 厂商行为（真卡实测） | 本包行为 |
| --- | --- | --- |
| backward | NotImplementedError（forward-only 构建） | **实装**（mha_bwd/mha_varlen_bwd）——超集 |
| flash_attn_combine | NotImplementedError | **实装**（纯 torch，遵循上游语义）——超集 |
| get_scheduler_metadata | NotImplementedError | 同（C API 无对应） |
| fp8 输入 | RuntimeError（htcore1600 门控） | 同文案（HCFLASH 仅 fp16/bf16） |
| fp16/bf16 + descale | 忽略 | 同（对齐） |
| qv（head_size_v≠512） | RuntimeError | 同文案；==512 时 NotImplementedError（C API 无 qv） |
| varlen seqused_q | 静默 NaN（路径损坏） | 显式 NotImplementedError |
| with_kvcache k/v | 忽略（不更新 cache） | 按文档实现（原地更新+参与注意力）——有意纠正 |
| with_kvcache cu_seqlens_q/cu_seqlens_k_new/rotary_seqlens | 校验/崩溃路径 | 显式 NotImplementedError |
| with_kvcache num_splits | 正常（FA3 自有 kernel） | **实装**（HCFLASH splitkv 无 trap；旧 FA2 路由曾强制 1） |
| return_softmax_lse 的 accumulator | num_splits>1 暴露部分和 | num_splits>1 暴露真实部分和（对齐）；否则空 tensor |
| cache_leftpad | （未测；C API 死参数） | 显式 NotImplementedError（拒绝静默忽略） |
| softcap | 该构建输出损坏（绑定层缺陷） | 文档 tanh-cap 语义，fp32 参考验证——**比厂商更正确** |
| deterministic | 接受（forward-only 无效应） | **实装**（反向确定性路径：dq_accum 分区 zeros） |

### 5.3 内核能力边界（HCFLASH 2.0.0 / htcore1000）

- head_dim：fwd ≤512、bwd ≤256、8 的倍数（内部 round 32，224→256）；实证档位
  {32,64,80,96,128,192,256}。
- dtype：fp16/bf16（fp8 无内核；htcore1600 系另有门控）。fp32 输入不支持（厂商同）。
- leftpad_k：C API 死参数（永不入 kernel params）。
- varlen-decode 面（cu_seqlens_q in kvcache / cu_seqlens_k_new / rotary_seqlens）：C API 无。
- alibi/attn_mask：C API 支持但 FA3 公共 API 面无对应参数——未暴露。
- scheduler metadata：C API 无（`get_scheduler_metadata` 抛 NotImplementedError）。
- flash_attn_combine：C API 无（本包 v3.1.0 起为纯 torch 实现）。

## 6. 已知限制

1. fp8 全架构不支持（HCFLASH 无 fp8 内核；厂商门控文案保留）。
2. qv / seqused_q / with_kvcache varlen-decode 面 / cache_leftpad 不支持（§5.2）。
3. dense/varlen 的 num_splits 为 no-op（C API 内部恒 1；与厂商可观测行为一致）。
4. GQA/MQA 反向需后端 group-reduce（已内建；dk/dv 中间缓冲按 h_q 头分配，显存峰值
   略高于 FA2 端 reduce-in-kernel 路径）。
5. V colmajor（stride(-3)==1）等非标准布局未验证（FA3 API 面不暴露；接口层已做
   last-dim 连续性规整）。
6. 库加载为进程级懒加载（首次调用加载 1.5GB .so，秒级）；多进程部署各自加载。

## 7. 目录结构

```
flash-attn-3-mars/
  flash_attn_3/__init__.py              # __version__ + re-export
  flash_attn_3/flash_attn_interface.py  # 公共 API + autograd + 路由 + 门控
  flash_attn_3/_hcflash.py              # HCFLASH C API ctypes 绑定
  flash_attn_interface.py               # 顶层 shim
  tests/                                # 源测试脚本（fa3_e2e / fa3_backward / fa3_error_parity）
  setup.py                              # 纯 Python wheel（版本线可 env 覆盖）
  README.md                             # 英文主入口（## 1. 上方放 [中文版](README_CN.md)）
  README_CN.md                          # 中文十节版（顶部放 [English](README.md)）
  LICENSE / AGENTS.md
  mars/                                 # 移植新增统一目录（规范 §6A 17 条）
    README.md                           # mars 目录说明 + 维护技能 + 分工
    QUICK_START.md                      # 详细构建/环境搭建/验证/运行步骤
    ENV.md                              # 真机环境快照（无 IP/凭据）
    PERF.md                             # 性能基准与平台特性优化台账
    benchmarks/                         # 基准脚本 + 原始数据（jsonl/out/cross_raw）
    PROMPT.md / requirements.txt        # 完整提示词 / 依赖单一事实源
    docs/                               # README / PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK
    reports/                            # 覆盖率清单（四态）+ 专项报告 + charts/
    ops/                                # 算子能力面与算子测试报告
    samples/                            # Demo 案例（dense-fwd-bwd/）
    tests/                              # 可复现测试副本（与根 tests/ 同步）
    scripts/install_deps.sh             # 离线感知依赖安装
    tools/rust-hcflash-host/            # Rust host FFI 对照实验源码
```

> `mars/tests/` 为根目录 `tests/` 的同源副本（可复现入口）；两处同步维护。
> 测试覆盖明细（函数 API 5/6、算子 20/27）见 `mars/reports/api-coverage.md` /
> `ops-coverage.md`；测试报告见 `mars/ops/REPORT.md`；README「功能」节摘要与之一致。
> 迁移/调优历史与技能反哺去向见 `mars/docs/PORT-HISTORY.md`；已知问题见 `mars/docs/KNOWN-ISSUES.md`。

无 CI 配置、无构建脚本依赖（纯 Python wheel，任何能跑 pip 的环境可构建）。
### 审计与 runner 复现记录（AGENTS.md 承载，不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-24 | 推送前全树审计（`audit.sh` 含 README_CN.md） | PASS | 禁串/CI/运维/X 型号/README GPU 与 SDK 版本号检查均通过 |
| 2026-12-24 | 中英双版 README 整理 | 完成 | `README.md`（英文默认，`## 1.` 上方 `[中文版](README_CN.md)`）+ `README_CN.md`（顶部 `[English](README.md)`），两版十节同口径 |
| 2026-12-31 | README 对齐（老板对齐令 item 105）：十节+序号化 | 完成 | 双版 §3 统一为最新四方对比口径（fa3-301/fa2-283/FA2 原生/FA3 原生）；版本表与 §9 补 `v3.1.0-optimized`；描述性内容全部序号化、消灭 >450 字大段；audit.sh 全树 AUDIT PASS（禁串/CI/运维/X 型号/README GPU 与 SDK 版本号均无命中） |

- **Runner 真机复现记录（2026-12-24，Mars GPU，venv-fa3-hcflash）**：
  - `PYTHONPATH=<repo> python mars/tests/fa3_e2e.py`：rc=0，`32 checks, 0 FAIL / ALL PASS`；
  - `PYTHONPATH=<repo> python mars/tests/fa3_backward.py`：rc=0，`32 pass, 0 fail`；
  - `fa3_error_parity.py` 为双环境捕获对比脚本（单独跑时捕获本包异常清单），README §6 给出与另两条一起运行的方式。
- **一键 runner（2026-12-25 新增，§5A runner 可复现门禁）**：`bash mars/tests/run_all.sh`
  （GPU1 + flock 排队 + PYTHONPATH=<repo> 测仓库树 + HCFLASH 运行时库路径 + 仓库结构自检 +
  测毕 ht-smi 复核）；真机终验 **ALL PASS**（venv-fa3-310，fa3 3.1.0 + fa2 2.6.3 底座）：
  e2e `32 checks, 0 FAIL` + backward `32 pass, 0 fail` + parity rc=0。

### 双后端形状路由（2026-12-25）

- `flash_attn_3/flash_attn_interface.py` 中 `flash_attn_func` 对 d=64、S≤4096 的 dense 常规形状（无 window/softcap/qv/descale/extra splits）路由到自编译 FA2 内核前向（`_Fa2RoutedFunc` autograd 包装），反向走本包 HCFLASH `mha_bwd`；env `FA3_ROUTE_D64_FA2=0` 可一键回退纯 HCFLASH。
- 同轮交错 A/B 两轮：d=64 均值 77.46→86.57（+16.8%）、84.22→93.02（+17.3%），整体 1.122× / 1.044×；`fa3_e2e.py` 32/32、`fa3_backward.py` 32/32 PASS。原始数据 `mars/benchmarks/fa3_ab_{pure,dual}{1,2}.jsonl`。

### 按形状路由表 + 三方对比结论（2026-12-25 最终）

- 路由表（dense 常规形状）：`d=64` 全序列、`d=128 and S<=4096` → 自编译 FA2 内核前向；`d=128 S>=8192` 及其他 → HCFLASH；反向恒走 HCFLASH。模块级缓存 `_fa2` 避免每次调用 import 查找；`FA3_ROUTE_D64_FA2=0` 回退纯 HCFLASH。
- 最终两轮同轮交错三方 A/B（FA3 本仓 / FA2-283 调优 / FA2 原生，24 形状 fp16）：
  - 轮1：101.16 / 102.01 / 99.08 TFLOPS（fa3/283=0.989×、fa3/native=1.044×）；
  - 轮2：96.88 / 97.36 / 94.20 TFLOPS（fa3/283=0.998×、fa3/native=1.056×）；
  - 结论：FA3 与调优 FA2 主线基本持平（~1% 内），稳定领先 FA2 原生约 5%；e2e 32/32 + backward 32/32 PASS。
  - 原始数据：`mars/benchmarks/f3fin_r{1,2}_*.jsonl`。

### 归档与四方对比（2026-12-25）

- 命名口径：`fa3-301` = 本仓 Mars 开发版本；`fa2-283` = FA2 Mars 开发版本；`fa2 native` / `fa3 native` = 厂商预编译二进制。
- 归档报告 `mars/reports/FA3_OPTIMIZATION_ARCHIVE.md`；四方图表 `mars/reports/charts/fa3_301_fourway.{svg,png}`；两轮同轮交错原始数据 `mars/benchmarks/f4_r{1,2}_*.jsonl`。
- 结论：`fa3-301` 相对 `fa3 native` 1.268× / 1.415×，与 `fa2-283` / `fa2 native` 同水平；`fa3 native` 无 host tuning 层、d=64 严重回退，为四方最弱。

### 热路径剖析与 varlen 路由（2026-12-25）

- 热路径实测：dense 路由快路径 0.6716 ms vs FA2 直调 0.6717 ms，route check 0.0016 ms → Python 开销已消除。
- `flash_attn_varlen_func` 增加保守路由（d=64 全序列、d=128 S≤2048 → 自编译 FA2 varlen 前向；d=128 S≥4096 → HCFLASH；反向恒走 HCFLASH `mha_varlen_bwd`），LSE 布局一致（4.8e-7），e2e 32/32 + backward 32/32 PASS；`FA3_ROUTE_D64_FA2=0` 同时回退。详见 `FA3_OPTIMIZATION_ARCHIVE.md` §6。
