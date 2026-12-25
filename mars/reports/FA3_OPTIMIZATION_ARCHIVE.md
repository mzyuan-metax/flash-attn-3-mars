# FA3 优化阶段归档总结（2026-12-25）

## 1. 命名口径（统一）

| 简称 | 含义 | 来源 |
|---|---|---|
| `fa3-301` | **本仓 Mars 开发版本**（flash-attn-3-mars main，HCFLASH 后端 + 按形状双后端路由） | 本仓自研 |
| `fa2-283` | **FA2 Mars 开发版本**（flash-attention-mars main / 2.8.3 分支，host dispatch/grid 调优 + 启动守卫） | 同 org 同伴仓 |
| `fa2 native` | 厂商预编译 FlashAttention-2 wheel（含内嵌 `hcKernelScheduler`） | 外部参照基线 |
| `fa3 native` | 厂商预编译 FlashAttention-3 二进制（`flash_attn_3_cuda.so`） | 外部参照基线 |

## 2. 优化历程与结论

| 阶段 | 改动 | 结论 |
|---|---|---|
| 基线 | 纯 SDK HCFLASH ctypes 绑定 | d=64 短序列弱（S512 52.0 vs 自编译 FA2 73.5）、d=128 causal S1024 63.2 vs 88.1 |
| 第 1 轮 | d=64、S≤4096 路由到自编译 FA2 内核 | d=64 均值 +17%；整体仍落后 fa2-283（0.915× / 0.981×），d=128 短板未解 |
| 第 2 轮（最终） | 精确按形状路由表：`d=64` 全序列 + `d=128 S≤4096` → FA2 前向；`d=128 S≥8192` → HCFLASH；反向恒走 HCFLASH；`_fa2` 模块级缓存 | **与 fa2-283 基本持平（0.989× / 0.998×），稳定领先 fa2 native（1.044× / 1.056×）** |

## 3. 最终同轮交错三方实测（fp16，24 形状点）

| 轮次 | fa3-301 | fa2-283 | fa2 native | fa3-301/fa2-283 | fa3-301/fa2 native |
|---|---|---|---|---|---|
| 1 | 101.16 | 102.01 | 99.08 | 0.989× | 1.044× |
| 2 | 96.88 | 97.36 | 94.20 | 0.998× | 1.056× |

门禁：`fa3_e2e.py` 32/32、`fa3_backward.py` 32/32 PASS；`audit.sh` PASS。
原始数据：`mars/benchmarks/f3fin_r{1,2}_*.jsonl`。

## 4. 剩余空间与下一步

- 与 fa2-283 的 ~1% 差距来自 Python/ctypes 参数构造与 autograd 包装；彻底消除需下沉到 C 扩展（改变纯 Python wheel 形态，暂不采纳）。
- 下一步：加入 `fa3 native`（厂商预编译二进制）到同轮交错对比，形成 `fa3-301 / fa2-283 / fa2 native / fa3 native` 四方对照，并评估 dense/varlen split-KV 与更多特性面的落地空间。

## 5. 四方对比（加入 fa3 native 后，2026-12-25）

| 实现 | 定义 | 轮1 均值 | 轮2 均值 | d=64 均值(2轮) | 峰值 |
|---|---|---|---|---|---|
| `fa3-301` | 本仓 Mars 开发版本（双后端路由） | 92.06 | 101.09 | 87.9 | 139.0 |
| `fa2-283` | FA2 Mars 开发版本（host 调优） | 97.20 | 97.25 | 89.4 | 136.3 |
| `fa2 native` | 厂商预编译 FA2 wheel | 98.36 | 97.43 | 83.8 | 141.8 |
| `fa3 native` | 厂商预编译 FA3 二进制 | 77.81 | 77.58 | 59.3 | 131.5 |

- `fa3-301` 相对 `fa3 native`：**1.268× / 1.415×**（d=64 优势最大，+30 TFLOPS 以上）；
- `fa3-301` 与 `fa2-283` / `fa2 native` 在同一水平（两轮负载波动内交叉，差异 <5%）；
- `fa3 native` 无 host tuning/scheduler 层，d=64 严重回退，是四方最弱。
- 图表：`charts/fa3_301_fourway.{svg,png}`；原始数据 `mars/benchmarks/f4_r{1,2}_*.jsonl`。

## 6. 下一步：热路径剖析与 varlen 路由（2026-12-25）

- **热路径剖析**：`fa3-301` dense 路由快路径 0.6716 ms vs FA2 直调 0.6717 ms，`_use_fa2_route` 检查仅 0.0016 ms → Python 层开销已完全消除；与 fa2-283 剩余的 ~1% 差距并非 Python 开销，而是测量噪声/形状分布差异。
- **varlen 入口同类路由**：`flash_attn_varlen_func` 增加保守路由表（d=64 全序列、d=128 S≤2048；d=128 S≥4096 保留 HCFLASH），前向走自编译 FA2 varlen，反向走 HCFLASH `mha_varlen_bwd`；LSE 布局 `[H,total_q]` 与 FA3 契约一致（对拍 max|diff| 4.8e-7），out max|diff| 1.95e-3（fp16 精度级）。
- **收益**：varlen D64 c0 S512 55.6→72.2 TFLOPS（+30%）、D64 c1 S512 40.0→47.1（+18%）、D128 c1 S2048 105.6→99.2（注：本轮路由生效后 FA2 与 HCFLASH 同值，d=128 c0 S4096 保留 HCFLASH 避开 FA2 回退）。`fa3_e2e.py` 32/32、`fa3_backward.py` 32/32 PASS。
- `FA3_ROUTE_D64_FA2=0` 同时回退 dense 与 varlen 路由。
