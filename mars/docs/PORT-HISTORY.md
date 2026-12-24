# PORT-HISTORY — flash-attn-3-mars 版本移植记录

> 上游设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) 的 FlashAttention-3 公共 API（BSD-3-Clause）。
> 本仓为 **FlashAttention-3 公共 API 的 Mars 源码实现**，非厂商二进制重打包。GPU 泛称 Mars GPU。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | FlashAttention-3 公共 API 契约 | 3.10.2.6 | 纯 Python 实现 FA3 6 个公共 API（签名/报错契约/布局/causal 底右对齐），路由到 FA2 hpcc 内核（forward-only） | 沿用 FA2 内核性能（峰值 ~102 TFLOPS） | e2e 32/32 PASS，报错契约对齐厂商参照 | tag `v3.0.0` |
| 2026-12-23 | FlashAttention-3 公共 API 契约 | 3.10.2.6 | 计算后端切换为 SDK 的 HCFLASH 原生内核库（`libhcFlashAttn.so`，ctypes 直绑），支持 dense/varlen/kvcache 与反向 | d=128 前向峰值 102.2 → **145.2**（+42%），d=64 93.8 → **114.4**（+22%） | e2e 32/32、backward 32/32；kvcache split-KV 无 trap | tag `v3.0.0-hcflash`（`9e9ad46`） |
| 2026-12-23 | 同上 | 3.10.2.6 | 新增纯 torch `flash_attn_combine`（logsumexp 归并），版本号升至 3.1.0 | 内核不变，性能与 v3.0.0-hcflash 同级 | e2e 32/32、backward 32/32、combine 对拍 maxdiff 0.0 | tag `v3.1.0`（`24efcdb`） |
| 2026-12-24 | 同上 | 3.10.2.6 | 发布五实现对比报告与图表；按最新规范重整 `mars/` 目录与英文 README | 汇总性能台账入 `mars/PERF.md` | 文档/目录重组（代码不变） | `main` |

## 转支持记录（§5A「初判不支持 → 转支持」）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| 反向传播（dense / varlen / qkvpacked × fp16/bf16 × causal × GQA × softcap × deterministic） | 2026-12-19 / v3.0.0（初判按厂商参照 forward-only 契约抛 NotImplementedError） | 2026-12-23 / v3.0.0-hcflash | 原路由的 FA2 API 层曾按厂商契约关闭反向；切换 HCFLASH 后端后发现其 C API 自带 `mha_bwd`/`mha_varlen_bwd` | 在 `_hcflash.py` 中接入 bwd C API，补齐 varlen lse scatter、GQA dk/dv group-reduce、deterministic `dq_accum` 分区 | `mars/tests/fa3_backward.py` **32/32 PASS**（dq/dk/dv ≤4.4e-3；varlen 含 S8192 ≤1.8e-3） | `9e9ad46` |
| `flash_attn_combine` | 2026-12-19 / v3.0.0（C API 无 `mha_combine`，初判抛 NotImplementedError） | 2026-12-23 / v3.1.0 | 厂商 C++ `mha_combine` 未在 HCFLASH C API 导出，但 combine 数学语义（按 lse 加权归并 partial out）可用 torch 算子等价表达 | 纯 torch `logsumexp(lse)` + `exp(lse_s - lse)` 加权归并，支持 dense/varlen 布局与 `out_dtype` | 与手工 fp32 归并参考对拍 maxdiff 0.0；e2e 通过 | `24efcdb` |

> 注：上两项为**超出厂商参照（forward-only 构建）的有意超集**；在厂商参照上它们本就抛 NotImplementedError，
> 在本包中由「不支持（契约镜像）」转为「支持」。覆盖率仍按 6 个公共 API 与上游语义口径统计
> （`get_scheduler_metadata` 仍不支持，见 `../reports/api-coverage.md`）。

## 反哺去向（§0.10 技能反哺追溯）

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-flash-attn-3` | HCFLASH 代际（v3.0.0-hcflash/v3.1.0）现状：ctypes 直绑 libhcFlashAttn、反向与 combine 超集、kvcache split-KV 无 trap 而 FA2 splitkv 有 ATU trap、d=128 峰值 145.2、相对厂商二进制 1.36× | 2026-12-24 |
| ② Mars 平台技能 | `mars-hpcc-gpu-specs` / `mars-hpcc-dev-libraries` | HCFLASH C API（torch 无关 `extern "C"`）可直接 ctypes 直绑；kvcache split-KV 正常（1..128）与 FA2 splitkv kernel 的 ATU trap 形成平台对照 | 2026-12-24 |

> 注：技能反哺已完成双写落地——项目技能 `mars-hpcc-flash-attn-3` 与平台技能 `mars-hpcc-gpu-specs`、`mars-hpcc-dev-libraries`
> 均已更新至权威资产库 `mars-hpcc-agents` 与本地 `~/.dsh/skills/`，并登记 `skills/CHANGELOG.md`（资产库提交 `6a52c09`、`637f7f6`）。
