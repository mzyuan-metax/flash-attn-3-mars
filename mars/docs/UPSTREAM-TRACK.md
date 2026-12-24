# UPSTREAM-TRACK — flash-attn-3-mars 上游同步追踪

> 上游：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（FlashAttention-3 API 面）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支/tag |
|---|---|---|---|---|
| 2026-12-19 | FlashAttention-3 API 契约基线（厂商 wheel 蓝图 + 上游 `hopper/flash_attn_interface.py`） | 首次实现 FA3 公共 API（6 函数），后端先路由 FA2 hpcc 内核 | e2e 32/32 PASS，报错契约逐字对齐厂商参照 | tag `v3.0.0` |
| 2026-12-23 | 同上（API 面不变，切换内核后端） | 后端改为 SDK HCFLASH 原生内核；支持反向与 split-KV | e2e 32/32、backward 32/32 | tag `v3.0.0-hcflash` |
| 2026-12-23 | 上游 combine 语义参考 | 新增纯 torch `flash_attn_combine`，版本 3.1.0 | combine 对拍 maxdiff 0.0 | tag `v3.1.0` |

## 同步策略

- **API 面跟踪**：本包对齐的是 FA3 的**公共 Python API 契约**（签名、默认值、返回结构、报错语义）；
  若上游 API 增加新函数/参数，按「先验证后端能力、能实装则实装、不能实装则按契约报错并记入缺口清单」处理。
- **Hopper 内核不追踪**：上游 `hopper/` SM90 内核代码依赖本硬件不具备的 ISA 单元，不纳入同步计划。
- **tag 策略**：tag 命名 `v<包版本>`（历史 tag `v3.0.0-hcflash` 保留）；不自动移植上游 tag 分支。
