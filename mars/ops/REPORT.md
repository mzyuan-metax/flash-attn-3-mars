# 算子测试报告 — flash-attn-3-mars

> 环境：Mars GPU 真卡，fp16/bf16，vs fp32 精确参考（显式 einsum softmax + autograd；底右 causal）。

## 1. 前向算子族（e2e 32/32 PASS；探针矩阵全过）

| 算子形态 | 实测结果（max\|diff\| 或说明） |
|---|---|
| dense fwd（causal/non-causal）fp16 / bf16 | 2.4e-4~1.1e-3（fp16）/ 7.7e-3~9.0e-3（bf16） |
| MQA / GQA | ≤1.0e-3（Hq8/Hk2 等） |
| sliding window `(16,0)` | 9.6e-4 |
| softcap（tanh-cap） | 9.9e-4 |
| varlen plain / causal / seqused / cu_q≠cu_k | 3.6e-4 ~ 8.8e-4；cu_q≠cu_k 2.6e-4 |
| kvcache plain / paged / batch_idx / rotary / append | 8.0e-5 ~ 3.0e-4；append 写入区 diff=0.0 |
| kvcache split-KV（num_splits=4，Sk=4096） | **3.0e-5，无硬件 trap** |
| head_dim 档位 {32,64,80,96,128,192,256} | 5.8e-4 ~ 1.1e-3 |
| lse（全部用例） | ≤9.5e-7 |
| causal 底右对齐（Sq=256/Sk=512） | 1.4e-4 ~ 1.7e-4 |

## 2. 反向算子族（`fa3_backward.py` 32/32 PASS）

| 算子形态 | 实测结果 |
|---|---|
| dense bwd（fp16/bf16 × causal × GQA × softcap × deterministic） | vs fp32 autograd ≤4.4e-3 |
| varlen bwd（含 `[8192]` 段与 causal varlen） | dq/dk/dv ≤1.8e-3 |
| qkvpacked bwd（5d / 4d） | 矩阵全过 |
| GQA/MQA bwd（后端 group-reduce） | ≤9.7e-4 |
| seqused_k + varlen bwd | 正确抛 `NotImplementedError`（C API 无此参数） |

## 3. combine 归并

纯 torch `flash_attn_combine` 与手工 logsumexp 加权归并参考对拍 maxdiff **0.0**（dense/varlen 布局均覆盖）。
