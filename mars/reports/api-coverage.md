# 函数 API 覆盖清单 — flash-attn-3-mars

> 覆盖类别：函数 API（本包对外暴露的公共函数面）。
> 口径：`flash_attn_3/__init__.py` re-export 的 6 个公共函数为分母；
> 支持 = 真卡验证通过且行为对齐上游/文档语义（含有意超集与有意纠正，见 AGENTS.md §5.2）。
> 逐项数据与方法见 [AGENTS.md](../../AGENTS.md) §4/§5；测试代码 `mars/tests/`（可复现）。

**覆盖率：5/6 = 83%**（函数级；功能面明细见下）

## 支持清单（5，状态均为 `支持` ✅；backward/combine 扩展能力见功能面说明）

| API | 说明 | 验证方式 / 结果 |
|---|---|---|
| `flash_attn_func` | dense 前向/反向：MQA/GQA、causal（底右对齐）、sliding window、softcap（tanh-cap）、`return_attn_probs`→`(out, lse)` | `mars/tests/fa3_e2e.py` 32/32、`fa3_backward.py` 32/32（vs fp32 参考 ≤9e-3） |
| `flash_attn_qkvpacked_func` | qkvpacked 5d `[B,S,3,H,D]` 与 4d GQA-packed（`num_heads_q`）；前向+反向 | 同上（e2e/backward 矩阵含 qkvpacked 族） |
| `flash_attn_varlen_func` | varlen 前向/反向：`seqused_k`、`cu_seqlens_q ≠ cu_seqlens_k`、varlen lse `[H,total]` | e2e varlen 族全过；varlen bwd ≤1.8e-3 |
| `flash_attn_with_kvcache` | paged（`page_table`）、`cache_batch_idx`、rotary（interleaved/非 interleaved）、k/v 原地更新并参与注意力、split-KV（`num_splits` 1..128，0=启发式，fp32 accumulator 真实返回）、`return_softmax_lse` 4 元组 | e2e kvcache 族全过（append 写入区 diff=0.0；split-KV 3.0e-5） |
| `flash_attn_combine` | `out_partial`/`lse_partial` split 归并（纯 torch：logsumexp + 按 lse 归一化加权；dense/varlen 布局）——上游语义超集（厂商此平台 NotImplementedError） | e2e + 单测 vs 手动归并参考 |

## 不支持清单（1，含原因）

| API | 原因 |
|---|---|
| `get_scheduler_metadata` | HCFLASH C API 无对应入口；抛 `NotImplementedError`（与厂商文案逐字一致） |

## 功能面不支持项（含原因；函数内部参数级）

| 项 | 原因 |
|---|---|
| fp8 输入 | HCFLASH 内核仅 fp16/bf16（库级门控，报错文案与厂商一致） |
| fp32 注意力输入 | 内核不支持（厂商同） |
| `qv`（head_size_v） | ≠512 拒绝（门控文案对齐）；==512 未实现（C API 无 qv 参数） |
| varlen `seqused_q` | C API 无对应（厂商该路径静默 NaN——本包显式拒绝，更安全） |
| with_kvcache 的 varlen-decode 面（`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`） | C API 无对应参数 |
| `cache_leftpad` | C API 死参数（`leftpad_k` 恒 nullptr）——显式拒绝而非静默忽略 |
| dense/varlen 的 `num_splits` | 调度 no-op（C API 内部恒 1；与厂商可观测行为一致；with_kvcache 例外——已实装） |
| head_dim > 512（fwd）/ > 256（bwd）、非 8 倍数 | 内核能力边界（内部 round 32；接口层做 8 倍数零填充规整） |
| alibi / attn_mask | C API 支持但 FA3 公共 API 面无对应参数——未暴露 |

## 初判不支持（待深挖）与转支持记录

- **初判不支持（待深挖）**：无挂起项。
- **转支持（⬆️）**：`flash_attn_combine` 在 v3.0.0 线曾抛 `NotImplementedError`（C API 无入口），
  v3.1.0 起以纯 torch 实现转为支持（真卡对拍 maxdiff 0.0），追溯见 [PORT-HISTORY.md](../docs/PORT-HISTORY.md)。
- `get_scheduler_metadata` 状态为 `不支持` ❌（HCFLASH C API 无对应入口，报错文案与参照一致）。
