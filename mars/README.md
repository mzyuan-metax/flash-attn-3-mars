# mars/ — flash-attn-3-mars 移植新增目录

> 移植项目新增的全部文件统一存放于此（包源码结构保持原样；规范见维护技能 `mars-hpcc-github` §6A）。
> GPU 泛称 Mars GPU。本目录不含厂商标识/运维凭据；SDK 版本号与 mars 版本标识允许出现在本目录
> （根 `README.md` 禁 SDK 版本号）。

## 目录用途

| 子目录/文件 | 用途 |
|---|---|
| `README.md`（本文件） | mars 目录总说明 + 维护技能 + 与根 README/AGENTS 的分工 |
| `QUICK_START.md` | 快速上手：详细构建（纯 Python wheel）、环境搭建、验证与运行步骤 |
| `ENV.md` | 离线真机环境快照（SDK/HCFLASH/环境变量/venv；无 IP/凭据） |
| `PERF.md` | 性能基准与平台特性性能优化台账（对照口径 + 实测绝对值 + 优化前后/回退条件） |
| `benchmarks/` | 性能基准脚本与原始数据（jsonl/out/log） |
| `PROMPT.md` | 完整提示词（根 README「提示词」节内联精简版的完整版） |
| `requirements.txt` | Python 依赖清单单一事实源（`scripts/install_deps.sh` 消费） |
| `docs/` | 项目文档：`README.md` 索引、`PORT-HISTORY.md`、`KNOWN-ISSUES.md`、`PORT-DIFF.md`、`UPSTREAM-TRACK.md` |
| `reports/` | 覆盖率清单（`api-coverage.md`、`ops-coverage.md`）+ 专项报告（版本性能、五实现对比等）+ `charts/` |
| `ops/` | 算子能力面与算子测试报告 |
| `samples/` | Demo 案例（`dense-fwd-bwd/` 一案例一文件夹） |
| `tests/` | 可复现测试脚本（`fa3_e2e.py`、`fa3_backward.py`、`fa3_error_parity.py`，与根 `tests/` 同源） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装） |
| `tools/` | 辅助实验工具（`rust-hcflash-host/`：Rust host FFI 对照实验源码） |

## 维护技能（仅列名，技能不随仓推送）

- `mars-hpcc-github`：仓库/README/AGENTS/发布/测试报告/目录结构规范（总维护技能）。
- `mars-hpcc-audit`：红线审计策略与判定（调用 `audit.sh` 引擎）。
- `mars-hpcc-offline-build`：离线真卡验证方法论。
- `mars-hpcc-flash-attn-3`：本包专属维护技能（FA3 API 契约与后端代际）。
- `mars-hpcc-flash-attention`：FA2 底座维护技能（历史 v3.0.0 线路由目标）。
- `mars-hpcc-gpu-specs`：Mars GPU 规格、warp64 与 kernel 能力矩阵。

## 与根 README.md / AGENTS.md 的分工

- **根 `README.md`**：英文主入口（十节规范；编译/验证/运行三节只留可复制代码块）。
- **`AGENTS.md`**：约束、架构决策（§2 设计取舍 16 条）、构建与验证数据、API 对齐/缺口；
  仓内 mars 版本标识与 SDK 版本号的唯一载体。
- **本目录（`mars/`）**：快速上手、环境快照、性能与优化台账、项目台账文档、覆盖率与专项报告、
  基准脚本与原始数据、Demo 案例与测试脚本。
