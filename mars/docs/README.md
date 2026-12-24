# mars/docs — flash-attn-3-mars 项目文档索引

| 文档 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（含版本线代际）+ **转支持记录** + 技能反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（含厂商参照实现的已知缺陷与本包处理） |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游差异说明（API 源码实现 + HCFLASH 内核后端；与 hopper CUDA 线关系） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游追踪与 tag 管理约定 |

## 分工

- **覆盖率摘要（四态清单）**：`../reports/`（`api-coverage.md`、`ops-coverage.md`）。
- **性能与优化台账**：`../PERF.md` + `../benchmarks/`。
- **详细构建/验证/运行步骤**：`../QUICK_START.md`；架构决策与约束：`../../AGENTS.md`。
- **环境快照**：`../ENV.md`。
