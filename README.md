# flash-attn-3-mars

## 概述

flash_attn_3 是 FlashAttention-3 公共 API 在 Mars HTHPCC（hpcc）栈上的源码实现：
以 FlashAttention-3 公共 API 为契约与行为参照、在我们自有的 FlashAttention-2 hpcc
移植之上构建的纯 Python 适配层（无自有编译扩展）。保持上游签名与行为契约
（forward-only），并已在真实 Mars GPU 上完成功能验证。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（FlashAttention-3 hopper 线 API 设计，BSD-3-Clause）。
> **Mars 版本**：`flash-attn-33.0.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 6 个公共函数签名/关键字/默认值/文档字符串与参照契约逐参对齐；按参数形态路由到
  FA2 的 dense / varlen / kvcache 三个入口
- dense 与 varlen 前向：MQA/GQA、causal（底右对齐）、sliding window、softcap
  （tanh-cap）、`return_attn_probs` → `(out, lse)`、qkvpacked（5d / 4d-GQA-packed）
- varlen `seqused_k`（直调 FA2 C++ 入口，语义实测一致）
- `flash_attn_with_kvcache`：paged（`page_table`）、`cache_batch_idx`、`cache_leftpad`、
  interleaved rotary（需 k/v）、`return_softmax_lse` 4 元组、int→int32 `cache_seqlens`
  转换；k/v 按文档语义原地更新并参与注意力（对参照实现已知缺陷行为的有意纠正）
- 报错契约逐字对齐（fp8 门控、qv 门控、backward/combine/scheduler 的
  NotImplementedError 文案）；调度面参数（attention_chunk/num_splits/pack_gqa/
  sm_margin/scheduler_metadata）接受并忽略（与参照实测行为一致）

**不支持 / 已知限制**：
- forward-only：反向传播、`flash_attn_combine`、`get_scheduler_metadata` 抛
  NotImplementedError（契约对齐，非能力上限）
- fp8 输入全架构不支持（FA2 后端无 fp8 kernel，运行时门控拒绝）
- qv（head_size_v≠512 拒绝；==512 未实现）、varlen `seqused_q`、
  with_kvcache 的 varlen-decode 面（`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`）
  不支持（显式 NotImplementedError）
- kvcache 无 split-KV 并行（FA2 split-KV kernel 在本栈硬件上触发 trap，强制
  num_splits=1；out/lse 数值不受影响，仅长 cache 解码并行度降低）
- 性能上限 = FA2：本包为纯 Python API 适配层、路由到 FlashAttention-2 kernel（自身无 kernel），
  吞吐上限即 FA2；全网格实测与厂商 FA3 对照见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)
- 继承 FA2 基础边界：head dim 支持范围与 FA2 实例化档位一致；不支持 fp32 注意力

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 3.0.0 | FA3 公共 API 契约镜像 + FA2 已验证后端路由，真卡 32/32 验证 |

## 编译

前置条件：纯 Python 包，无需编译器；任何可运行 pip 的环境可构建。
运行需已提供 torch 与 `flash_attn`（FA2 hpcc 版）；完整环境见 AGENTS.md。

```bash
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python -m pip install --no-index dist/flash_attn_3-*.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tests/fa3_e2e.py          # 端到端正确性（vs fp32 精确参考）
python tests/fa3_error_parity.py # 报错契约比对
```

测试条件：Mars GPU 真卡；端到端前向与 fp32 参考在精度内一致（32/32），报错契约
逐条比对；逐项测试数据与参照对比在 [AGENTS.md](AGENTS.md)。

## 运行

运行环境建法（隔离 venv 桥接 FA2 环境 + SDK 环境变量）见 [AGENTS.md](AGENTS.md)；
部署、Demo、模型与算子性能信息见 AGENTS.md。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）。Public API design based on
FlashAttention-3（Copyright (c) 2023, Tri Dao）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.