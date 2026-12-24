# 算子覆盖清单 — flash-attn-3-mars

> 覆盖类别：算子（本包经 HCFLASH 原生内核服务的前向/反向注意力算子能力面）。
> 口径：本包为纯 Python API 适配层，算子由 SDK HCFLASH 内核库（`libhcFlashAttn.so`）提供；
> 覆盖以「公共 API 面可触达的算子形态」计。真卡验证数据见 [AGENTS.md](../../AGENTS.md) §4；
> 测试代码 `mars/tests/`（可复现）。

**覆盖率：20/27 = 74%**（支持 20 项 = 前向 12 + 反向 8；不支持 7 项见清单。
其余表中 alibi/attn_mask、scheduler metadata 不计入分母——非 FA3 公共 API 算子参数面。）

## 支持清单（前向，状态均为 `支持` ✅）

| 算子形态 | 说明 | 验证 |
|---|---|---|
| dense attention fwd | fp16/bf16，`[B,S,H,D]`，causal（底右）/non-causal | e2e 32/32，max\|diff\| ≤9e-3 |
| MQA / GQA fwd | `Hq % Hk == 0` 头展开 | e2e + 探针（Hq8/Hk2） |
| sliding window fwd | `(window_left, window_right)` | 探针 9.6e-4 |
| softcap fwd | tanh-cap 语义（文档对齐，比厂商损坏路径更正确） | 探针 9.9e-4 |
| `return_attn_probs` fwd | → `(out, lse)`；dense lse `[B,H,S]` | e2e |
| varlen fwd | `seqused_k`、`cu_q ≠ cu_k`、lse `[H,total]` | e2e varlen 族 |
| qkvpacked fwd | 5d / 4d-GQA-packed | e2e |
| kvcache fwd | paged / `cache_batch_idx` / rotary 双模式 / k/v append 原地更新 | e2e kvcache 族 |
| split-KV fwd | `num_splits` 1..128（0=启发式），fp32 accumulator 真实部分和 | 探针 3.0e-5（无硬件 trap） |
| head_dim 档位 | 实证 {32,64,80,96,128,192,256}（8 倍数，内部 round 32） | 探针全档 |
| lse 数值 | 全用例 ≤9.5e-7 | 探针 |
| causal 语义 | 底右对齐（Sq≠Sk 全矩阵探针确认） | 探针 1.4e-4 |

## 支持清单（反向，状态均为 `支持` ✅；其中 backward 由初判不支持转为支持，见下节）

| 算子形态 | 说明 | 验证 |
|---|---|---|
| dense bwd | fp16/bf16 × causal × GQA × softcap × deterministic | backward 32/32（vs fp32 autograd ≤4.4e-3） |
| varlen bwd | 含 `[8192]` 段与 causal varlen | ≤1.8e-3 |
| qkvpacked bwd | 5d / 4d | backward 矩阵 |
| GQA/MQA bwd | 后端 group-reduce（dk/dv 按 h_q 头写出后归约） | ≤9.7e-4 |
| deterministic bwd | dq_accum 分区 zeros（确定性路径） | backward 矩阵 |
| softcap bwd | tanh-cap 反向 | backward 矩阵 |
| lse 布局往返 | varlen `[H,total]` ↔ 内核布局 gather/scatter | backward |
| seqused_k 拒绝 | 正确抛 NotImplementedError（不静默错误） | backward |

## 不支持清单（含原因）

| 项 | 原因 |
|---|---|
| fp8 注意力算子 | HCFLASH 内核仅 fp16/bf16（库级无 fp8 内核；门控文案对齐厂商） |
| fp32 注意力算子 | 内核不支持（厂商同） |
| qv 算子（head_size_v） | C API 无 qv 参数（d_q==d_v 硬校验） |
| varlen `seqused_q` 算子路径 | C API 无对应（厂商该路径静默 NaN——本包显式拒绝） |
| varlen-decode kvcache 算子面 | C API 无 `cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens` |
| `cache_leftpad` 算子参数 | C API 死参数（`leftpad_k` 恒 nullptr）——显式拒绝 |
| head_dim > 512（fwd）/ > 256（bwd） | 内核能力边界（C API 校验） |

> 不计入分母（非 FA3 公共 API 算子参数面）：alibi / attn_mask（C API 支持但公共 API
> 面无对应参数——未暴露）；scheduler metadata（C API 无，`get_scheduler_metadata`
> 抛 NotImplementedError——属函数 API 面，见 api-coverage.md）。

## 初判不支持（待深挖）与转支持记录

- **初判不支持（待深挖）**：无挂起项。
- **转支持（⬆️）**：反向算子族（dense/varlen/qkvpacked bwd）在 v3.0.0 线曾按参照 forward-only 契约初判不支持，
  2026-12-23 切换 HCFLASH 原生后端后转为支持并真卡验证（`fa3_backward.py` 32/32 PASS）；
  追溯记录见 [PORT-HISTORY.md](../docs/PORT-HISTORY.md)「转支持记录」与 [KNOWN-ISSUES.md](../docs/KNOWN-ISSUES.md)。
- 上方「不支持清单」7 项均带具体原因（C API 缺口/内核 dtype 或维度边界/死参数），状态为 `不支持` ❌。
