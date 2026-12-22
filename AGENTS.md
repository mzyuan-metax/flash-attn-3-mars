# AGENTS.md — flash_attn_3 (HPCC/Mars adaptation layer)

> 面向 AI agent 与开发者：本仓库是什么、架构设计决策、如何构建、真卡验证数据、
> API 对齐/缺口清单与已知限制。本文件不含任何禁串与凭据。

## 1. 仓库概述

- **项目**：`flash_attn_3` —— FlashAttention-3 公共 API 的 Mars HTHPCC 栈源码实现。
- **Mars 版本**：`flash-attn-33.0.0-hpcc3.10.2.6`。
- **定位**：**源码移植/自维护包**，不是厂商二进制的重打包。以厂商 flash_attn_3
  wheel 内的可读 Python 层为 **API 契约 + 行为参照**（蓝图），在我们自有的
  FlashAttention-2 HPCC 移植（`flash_attn` 2.6.3，flash-attention-mars 源码树产物）
  **之上**构建我们自己的实现层。
- **形态**：纯 Python 包（无自有编译扩展），`py3-none-any` wheel；
  版本线 `3.0.0+mars<SDK 版本>torch<torch 版本>`（对齐厂商 wheel 命名）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore1000（Mars GPU）。
- **forward-only**：反向传播、`flash_attn_combine`、`get_scheduler_metadata`
  抛 `NotImplementedError`——与厂商版在此平台的 forward-only 行为一致。

## 2. 架构设计

```
flash_attn_3/                      ← 本包（API 适配层，纯 Python）
  __init__.py                      ← __version__="3.0.0" + re-export 6 函数
  flash_attn_interface.py          ← 公共函数 + autograd Function + 路由
flash_attn_interface.py            ← 顶层 re-export shim（与厂商包结构一致）
        │
        ▼ 运行时依赖（不在本 wheel 内声明，目标栈 out-of-band 提供）
flash_attn 2.6.3 (hpcc)            ← FlashAttention-2 内核（flash-attention-mars 构建）
  flash_attn_2_cuda                ← C++ 扩展（fwd / varlen_fwd / fwd_kvcache）
```

### 2.1 路由（`_flash_attn_forward` 内部）

厂商版 `_flash_attn_forward` 是单一 C++ 入口（`fa3_fwd`）的多路复用；我们按
参数形态路由到 FA2 的三个入口：

| 条件 | 路由 | 说明 |
| --- | --- | --- |
| `cu_seqlens_q` 非空 | varlen | 无 `seqused_k` → `flash_attn.flash_attn_varlen_func`；有 → 直调 `flash_attn_2_cuda.varlen_fwd`（FA2 公开 API 未暴露 `seqused_k`） |
| `k_new`/`v_new`/`page_table`/`kv_batch_idx`/`leftpad_k`/`rotary_*` 任一非空，或（dense 且 `seqused_k` 非空） | kvcache | 直调 `flash_attn_2_cuda.fwd_kvcache`（需要 `softmax_lse`；FA2 公开包装只返回 out） |
| 其余 | dense | `flash_attn.flash_attn_func`（`dropout_p=0`，`return_attn_probs=True` 取 `(out, lse)`） |

qkvpacked：5 维 `[B,S,3,H,D]` unbind、4 维 GQA-packed 按 `num_heads_q` split，
之后与 dense 同路（与厂商版数据流一致，便于逐行对照）。

### 2.2 设计决策（含理由）

1. **镜像厂商文件结构**：公共函数签名/关键字名/文档字符串/返回契约、autograd
   Function 类名与 ctx 字段、私有 helper（`_flash_attn_forward` 34 参形态）全部
   与厂商 `flash_attn_3/flash_attn_interface.py` 对齐——任何按厂商 API 编写的
   调用方零改动切换；两文件可逐行 diff 审计。
2. **forward-only 对齐**：`_flash_attn_backward` 抛厂商同文案
   `"flash_attn_3 backward pass is not yet implemented for the HPCC backend. Only forward pass is currently supported."`；
   `flash_attn_combine` / `get_scheduler_metadata` 同文案抛 `NotImplementedError`。
   （FA2 内核本身有反向，但厂商契约是 forward-only，按契约对齐；如未来需要反向，
   路由层已具备接入 FA2 backward 的全部信息。）
3. **fp8 门控**：q/k/v 任一为 `float8_e4m3fn`/`float8_e5m2` →
   `RuntimeError("only htcore1600 series support fp8 attention")`（厂商同文案，
   真卡实测一致）。fp16/bf16 输入 + descale 参数 → **接受并忽略**（厂商实测行为：
   输出与不传 descale 逐位一致）。FA2 后端无 fp8 kernel，任何架构均不支持 fp8
   ——在 htcore1000 上观测行为与厂商完全一致。
4. **qv 门控**：`qv.shape[-1] != 512` → `RuntimeError("q_v is only supported for head_size_v == 512")`
   （厂商同文案）；`== 512` → `NotImplementedError`（FA2 无 qv 实现，文档化缺口）。
5. **调度面透传**：`attention_chunk`/`num_splits`(dense/varlen)/`pack_gqa`/
   `sm_margin`/`scheduler_metadata` 为 FA3 调度面——真卡实测厂商版对
   `attention_chunk`（任意值）与 `num_splits`/`pack_gqa`/`sm_margin` 的输出
   **逐位不变**（纯调度提示，不改数学）→ 我们接受并忽略，行为与厂商一致。
   `flash_attn_with_kvcache` 的 `num_splits` 例外：透传给 FA2（见 2.3 强制为 1 的原因）。
6. **kvcache `num_splits` 强制为 1**：FA2 的 split-KV kernel
   （`flash_fwd_splitkv_kernel`）在 htcore1000 上**任何 num_splits>1 都触发硬件
   trap**（`xnack: kernel causes atu address translation error`），包括
   `num_splits=0` 启发式选中 split 时（paged 路径实测复现）。split 是纯性能优化
   （数学等价），强制 1 后 out/lse 不受影响，仅损失解码并行度。
7. **`return_softmax_lse=True` 返回 4 元组** `(out, softmax_lse, out_accum,
   softmax_lse_accum)`（厂商契约）；FA2 在 kernel 内合并 KV split，accumulator
   两项为空 tensor（厂商版在 num_splits>1 时暴露部分和——差异文档化，out/lse 一致）。
8. **`seqused_q` 拒绝**：FA2 无此参数；且厂商版该路径实测**损坏**（seqused_q 等于
   cu_seqlens 差值即恒等情形时，输出对无 seqused 基线出现 NaN）→ 我们显式抛
   `NotImplementedError`（比厂商的静默错误更安全，差异文档化）。
   `seqused_k` 正常支持（直调 FA2 C++，语义实测与厂商一致：第 i 条序列使用
   `k[cu_k[i] : cu_k[i]+seqused_k[i]]`）。
9. **with_kvcache 的 k/v 语义按文档实现**：厂商 wheel 的 `flash_attn_with_kvcache`
   实测**忽略 k/v 参数**（不原地更新 cache、新 token 不参与注意力——与厂商自己的
   docstring 矛盾，真卡探针证实）。我们按 FA2 文档语义实现：k/v 原地写入
   cache（`cache_seqlens` 起始位置）并参与注意力（真卡验证 `inplace_diff=0`、
   输出对齐 fp32 参考）。依赖厂商版"k/v 被忽略"这一缺陷行为的调用方会看到差异
   ——此为有意纠正，非对齐目标。
10. **`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`（with_kvcache 的
    varlen-decode 面）拒绝**：FA2 不支持；厂商版该路径实测崩溃（reshape
    RuntimeError）。显式 `NotImplementedError` + 文档化。
11. **`cache_seqlens` dtype 门控**：非 int32 tensor →
    `RuntimeError("seqused_k must have dtype int32")`（厂商同文案）；int 标量
    自动转 `(batch,)` int32 tensor（厂商同逻辑）。
12. **causal 语义**：底右对齐（bottom-right）——FA2 2.6.3 原生语义，与厂商版真卡
    实测一致（Sq≠Sk 全矩阵探针）。注意 torch SDPA 的 `is_causal` 在本 torch 版本
    为**顶左对齐**，写测试参考时勿混用。
13. **无 fp8/dropout 入口**：FA3 API 无 dropout（我们内部恒 `dropout_p=0`）；
    `deterministic` 参数接受并透传（forward-only 下无观测效应）。
14. **上游 hopper 线源码不作移植对象**：上游 FA3 的 hopper 实现深绑 SM90 ISA
    （wgmma/TMA/cluster launch 等硬件特性），在 htcore1000 上属 ISA 级不可移植
    （3 轮 cu-bridge 尝试均告失败）；故本包走「契约镜像 + FA2 已验证后端路由」
    路线（§1 定位、§2.1 路由）。

### 2.3 与 FA2 的直调点

仅两处直调 `flash_attn_2_cuda`（其余走 FA2 公开 Python API）：
- `varlen_fwd`：为 `seqused_k`（FA2 公开 API 未暴露）；参数序与 FA2 自家包装一致。
- `fwd_kvcache`：为取回 `softmax_lse`（FA2 公开包装丢弃 lse）；参数序与 FA2 自家包装一致。

## 3. 构建

纯 Python 包，**无需编译器**：

```bash
cd flash-attn3-mars
# 版本线：默认 3.0.0+mars3.10.2.6torch2.13
# 可覆盖：FA3_WHEEL_VERSION 整体，或 MARS_HPCC_VERSION / FA3_TORCH_VERSION 分量
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
```

`install_requires`（torch/einops/packaging/ninja）对齐厂商 METADATA；
**flash_attn（FA2 2.6.3 hpcc）是运行时必需依赖**，但属目标栈 out-of-band 组件，
故意不写入 install_requires（离线 `--no-index` 可装性优先）；缺失时 import 抛
带说明的 `ImportError`。

### 3.1 目标环境（真卡机离线环境建法）

```bash
# 1) 已有 torch + flash_attn 2.6.3 的 venv（下称 $FA_VENV）
# 2) 建隔离 venv（--system-site-packages 实际指向 base conda，需 .pth 桥接 $FA_VENV）
$FA_VENV/bin/python -m venv --system-site-packages ~/venv-fa3-port
echo "$FA_VENV/lib/python3.12/site-packages" \
  > ~/venv-fa3-port/lib/python3.12/site-packages/_fa_venv_base.pth
# 3) 装 wheel
~/venv-fa3-port/bin/python -m pip install --no-index ~/fa3-port-wheels/flash_attn_3-*.whl
# 4) 运行环境（torch 依赖 libmpi.so.40）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
CUDA_VISIBLE_DEVICES=0 ~/venv-fa3-port/bin/python -c "import flash_attn_3"
```

## 4. 真卡验证数据（Mars GPU / htcore1000，2026-12-18）

测试脚本：`tests/fa3_e2e.py`（32 项，vs fp32 精确参考：einsum 精确 softmax、
底右 causal、GQA 头展开）+ `tests/fa3_error_parity.py`（报错契约）。
同一脚本在**本包 venv** 与**厂商参照 venv** 双跑；本包跑 `--dump`，厂商跑
`--compare` 得直接输出对比。GPU：Mars GPU #0，fp32 参考在 CPU/GPU 上浮点精确域。

### 4.1 本包 vs fp32 参考（32/32 PASS）

| 用例 | max\|diff\| | cos |
| --- | --- | --- |
| dense fp16 D64 fwd / causal | 4.449e-04 / 1.208e-03 | 1.000000 |
| dense fp16 D128 fwd / causal | 3.498e-04 / 9.384e-04 | 1.000000 |
| dense bf16 D64 fwd / causal | 3.483e-03 / 8.044e-03 | 0.999998 |
| dense bf16 D128 fwd / causal | 2.248e-03 / 8.465e-03 | 0.999998 |
| dense lse（8 用例） | ≤9.5e-07 | 1.000000 |
| MQA fp16 causal（Hk=1） | 9.067e-04 | 1.000000 |
| varlen fp16 fwd / causal（lens=[300,212] H8 D64） | 2.388e-04 / 8.368e-04 | 1.000000 |
| varlen fp16 causal + seqused_k（k 缓冲 padded） | 9.866e-04 | 1.000000 |
| qkvpacked 5d / 4d-GQA fp16 causal | 9.708e-04 / 9.604e-04 | 1.000000 |
| softcap fp16（tanh-cap 参考） | 3.067e-04 | 1.000000 |
| sliding window fp16（(16,0)） | 1.097e-03 | 1.000000 |
| kvcache decode fp16 / bf16 | 2.515e-04 / 2.377e-03 | 1.000000 / 0.999998 |
| kvcache paged fp16（page=256） | 1.276e-04 | 1.000000 |
| kvcache cache_batch_idx fp16 | 1.546e-04 | 1.000000 |
| kvcache causal fp16（Sq=4） | 2.311e-04 | 1.000000 |
| kvcache k/v append fp16（原地更新） | 1.681e-04（inplace_diff=0.0） | 1.000000 |
| kvcache rotary+append causal fp16 | 7.116e-04 | 1.000000 |
| kvcache return_softmax_lse 4 元组 + lse 数值 | 4.768e-07 | 1.000000 |

结构/门控断言：`return_attn_probs` dense 契约 (out, lse[B,H,S]) ✓；fp8 门控报错 ✓；
fp16+descale 忽略（diff=0）✓；attention_chunk/num_splits/pack_gqa/sm_margin
无操作（diff=0）✓。**stderr 零 HCR/ht 报错**（全程日志 grep=0）。

### 4.2 本包 vs 厂商参照（同输入直接对比）

| 用例族 | 本包 vs 厂商 max\|diff\| |
| --- | --- |
| dense fp16（D64/D128 × fwd/causal） | 2.441e-04 ~ 4.883e-04 |
| dense bf16（D64/D128 × fwd/causal） | 9.766e-04 ~ 3.906e-03 |
| MQA / varlen / varlen+seqused_k / qkvpacked | 2.441e-04 ~ 4.883e-04 |
| kvcache plain fp16 / bf16 | 6.104e-05 / **0.0**（逐位一致） |
| kvcache paged / batch_idx / causal fp16 | 0.0 ~ 1.221e-04 |

差异量级 = 两 kernel 各自的 fp16/bf16 舍入噪声（双方对 fp32 参考的偏差同量级），
无系统性偏移。kvcache k/v-append 与 rotary-append 两族存在**预期差异**（厂商忽略
k/v，见 §2.2-9），不列入对齐判定。

### 4.3 报错契约（本包 vs 厂商，逐条比对）

**完全一致**（类型+文案）：fp8 输入（含/不含 descale）、qv D≠512、backward
（dense/varlen）、`flash_attn_combine`、`get_scheduler_metadata`、int64
cache_seqlens、rotary 无 k/v。

**有意差异**（厂商路径损坏，见 §2.2-8/10）：`seqused_q`（厂商静默 NaN，本包
显式 `NotImplementedError`）；with_kvcache `cu_seqlens_q`（厂商校验/崩溃路径，
本包显式 `NotImplementedError`）。

### 4.4 厂商参照侧同矩阵结果（旁证）

厂商 venv 跑同一 e2e：核心矩阵 29/32 PASS，数值与本包对 fp32 参考的偏差逐用例
一致（如 dense fp16 D64 fwd 双方均 4.449e-04）；3 项 FAIL 均为厂商自身缺陷：
softcap（输出与任何合理 softcap 语义偏差 ~3.8，absmax 4.17 vs 正确 1.42，与 cap
值无关——判定该构建 softcap 路径损坏；本包 softcap 对齐文档 tanh-cap 语义）、
kvcache k/v append、rotary append（厂商忽略 k/v）。

### 4.9 性能基准（2026-12-22，全网格）

全网格（head_dim 64/128、hidden 2048、seqlen 512–16384、causal 开/关、fp16/bf16）实测，
与 fp32 SDPA 对拍正确性。结果与对照见 **`docs/PERFORMANCE.md`**。要点：
- 本包吞吐 = FA2（路由同一 kernel）：d=128 non-causal 峰值 **102.2 TFLOPS**，d=64 峰值 93.8。
- 正确性 `max|diff|` ≤ 0.011（fp16/bf16 精度级）。
- 厂商 FA3 原生 kernel d=128 non-causal 达 **136 TFLOPS**（本包 1.33×）——差距源于厂商有真实
  FA3 kernel，本包跑在 FA2 kernel 上。

## 5. API 对齐 / 缺口清单

### 5.1 完整对齐（真卡双验证）

- 6 个公共函数签名/关键字/默认值/文档字符串；`__init__` re-export；顶层 shim
- 布局 `[B,S,H,D]`；MQA/GQA（Hq % Hk == 0）；causal 底右对齐；sliding window；
  softcap（tanh-cap）；softmax_scale 默认 `(headdim_q+headdim_qv)**-0.5`
- `return_attn_probs` → `(out, lse)`；dense lse `[B,H,S]`、varlen lse `[H,total]`
- qkvpacked 5d + 4d GQA-packed（`num_heads_q`）
- varlen `seqused_k`（C++ 直调）
- with_kvcache：paged（`page_table`→FA2 `block_table`）、`cache_batch_idx`、
  `cache_leftpad`、rotary（interleaved，需 k/v——与厂商同规则同文案）、
  `return_softmax_lse` 4 元组、int→int32 cache_seqlens 转换
- fp8 门控文案、qv 门控文案、backward/combine/scheduler NotImplementedError 文案
- 调度面（attention_chunk/num_splits/pack_gqa/sm_margin/scheduler_metadata）
  接受+忽略（厂商实测无操作）

### 5.2 缺口 / 有意差异（均文档化）

| 项 | 厂商行为（真卡实测） | 本包行为 |
| --- | --- | --- |
| backward | NotImplementedError | 同（对齐） |
| flash_attn_combine / get_scheduler_metadata | NotImplementedError | 同（对齐） |
| fp8 输入 | RuntimeError（htcore1600 门控） | 同文案（FA2 无 fp8，任何架构均拒） |
| fp16/bf16 + descale | 忽略 | 同（对齐） |
| qv（head_size_v≠512） | RuntimeError | 同文案；==512 时本包 NotImplementedError（FA2 无 qv） |
| varlen seqused_q | 静默 NaN（路径损坏） | 显式 NotImplementedError |
| with_kvcache k/v | 忽略（不更新 cache） | 按文档实现（原地更新+参与注意力）——有意纠正 |
| with_kvcache cu_seqlens_q/cu_seqlens_k_new/rotary_seqlens | 校验/崩溃路径 | 显式 NotImplementedError |
| with_kvcache num_splits>1 或启发式 split | 正常（FA3 自有 kernel） | 强制 1（FA2 splitkv kernel 在 htcore1000 硬件 trap）；out/lse 不受影响 |
| return_softmax_lse 的 accumulator | num_splits>1 暴露部分和 | 空 tensor（FA2 kernel 内合并） |
| softcap | 该构建输出损坏（§4.4） | 文档 tanh-cap 语义，fp32 参考验证 |
| deterministic | 接受（forward-only 无效应） | 接受+透传 FA2（同无效应） |

### 5.3 FA2 基础能力边界（继承）

- head_dim：FA2 2.6.3 支持范围（≤256，按 8 的倍数/特定档）；厂商 `round_up_headdim`
  档位（64/96/128/192/256）在 FA2 侧由内核实例化决定，非常用档未验证。
- fp32 输入：FA2 不支持 fp32 注意力（厂商同）；fp8 见 §5.2。
- 反向：FA2 内核支持，但按契约未暴露（§2.2-2）。

## 6. 已知限制

1. forward-only（契约对齐，非能力上限——见 §2.2-2）。
2. kvcache 无 split-KV 并行（FA2 kernel 硬件缺陷规避，§2.2-6）——长 cache 解码
   并行度低于厂商版；数值不受影响。
3. fp8 全架构不支持（FA2 无 fp8 kernel）。
4. qv / seqused_q / with_kvcache varlen-decode 面不支持（§5.2）。
5. 性能上限 = FA2：本包为纯 Python 适配层、路由到 FA2 kernel，自身无 kernel，吞吐上限即 FA2
   （d=128 non-causal 峰值约 102 TFLOPS）；全网格实测与厂商 FA3 对照见 `docs/PERFORMANCE.md`。
   要突破 FA2 上限需接入真实 FA3 kernel（厂商 HCFLASH C API 或原生重写），已单独立项。

## 7. 目录结构

```
flash-attn3-mars/
  flash_attn_3/__init__.py          # __version__ + re-export
  flash_attn_3/flash_attn_interface.py  # 实现（公共 API + autograd + 路由）
  flash_attn_interface.py           # 顶层 shim
  tests/fa3_e2e.py                  # 32 项 e2e（vs fp32 参考 + dump/compare 双跑）
  tests/fa3_error_parity.py         # 报错契约捕获（双 venv 比对）
  setup.py                          # 纯 Python wheel（版本线可 env 覆盖）
  README.md / LICENSE / AGENTS.md
```

无 CI 配置、无构建脚本依赖（纯 Python wheel，任何能跑 pip 的环境可构建）。