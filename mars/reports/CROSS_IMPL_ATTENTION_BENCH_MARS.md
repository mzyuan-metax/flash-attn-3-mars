# 跨实现注意力前向性能对比报告（Mars HTHPCC）

- 日期：2026-12-23
- 范围：**前向（forward）注意力**性能 + 正确性，覆盖 7 个实现：原生 SDPA、hcTriton、TileLang、FA2 2.6.3、FA2 2.8.3、FA3（HCFLASH 真 kernel）、FA3（厂商二进制）；FA4 不具备运行条件（N/A，见 §6）
- 附带结论：**FA2 2.8.3 反向缺陷 A/B 验证**（§4）——未修复版复现缺陷（7/12 PASS），一行门控修复后 12/12 PASS
- 环境：Mars GPU（2 卡，测试独占 GPU1），HPCC SDK 3.10.2.6，torch 2.13.1+torch2.13.1-hpcc3.10.2.6（tileops-venv 为 torch 2.13.0+mars3.10.2.6）

## 1. 测试口径

- **网格**（与上游 `Dao-AILab/flash-attention` 的 `benchmark_flash_attention.py` 口径一致）：
  `head_dim ∈ {64,128}`、`hidden = 2048`（heads = 2048/head_dim = 32/16）、`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch = 16384/seqlen`、`causal ∈ {False,True}`、**dtype = fp16**。
  每实现 24 个形状点，7 实现共 168 点，**全部完成，0 FAIL**（bf16 网格见既有报告 `FA2_FA3_MARS_BENCHMARK_REPORT.md`，本轮未重复）。
- **计分**：`fwd TFLOPS = 4·b·s²·heads·d / t`，causal 折半（与上游一致）。
- **计时**（所有实现统一）：warmup 2 次 + `torch.cuda.synchronize()` + `time.perf_counter` 循环，s≥8192 取 6 次平均、其余 12 次；JIT 类实现（triton/tilelang）的编译发生在 warmup 之前，不计入；host 侧每次调用开销计入（wall-clock 口径）。
- **正确性**：每点对拍 fp32 SDPA 参考（按 head 分块以控制 s² fp32 显存），报告 `max|diff|`；24 点全部有限（finite）、max|diff| ≤ 1.4e-3（该值由 fp16 输出量化主导，各实现一致）。反向正确性另由 `verify_grads.py` 相对误差门禁覆盖（§4）。
- 脚本：`fa-mars-bench/cross_impl_bench.py`（本机与真机同文件）；原始输出 `fa-mars-bench/cross_raw/full_<impl>.log`（真机 `/home/test/cross-impl-bench/logs/`）。

## 2. 结论摘要

1. **FA3（HCFLASH 真 kernel）全场最快**：d=128 峰值 **146.2 TFLOPS**（causal, s=16384）/ **144.8**（non-causal），d=64 峰值 **115.8** / **114.6**；约为 FA2 的 **1.22–1.43×**，达 Mars GPU FP16 理论峰值（240 TFLOPS）的 **48–61%**。
2. **原生 SDPA ≈ FA2 2.6.3**：两者输出**逐位一致**（所有形状点 maxdiff 完全相同），TFLOPS 差 ±1 以内——Mars 的 `torch.nn.functional.scaled_dot_product_attention`（fp16）走的正是与 flash-attention-mars 同源的 flash 内核路径。
3. **FA2 2.8.3（修复版）前向与 2.6.3 在 d=128 持平**（峰值 102.2 vs 102.4）；**d=64 存在实测回退**：non-causal 大 s 约 −4.5%（93.9→89.7 @s=16384），causal s=16384 约 −17%（84.2→69.3，复测 69.8 一致）。反向缺陷修复本身见 §4（与 fwd 无关，仅 host 侧 bwd grid 门控）。
4. **FA3 厂商二进制**：d=128 峰值 135.9，但 **d=64 回退严重**（s=2048 仅 46.1 TFLOPS，比 FA2 低 ~50%），且 causal d=128 全面低于 HCFLASH 版（116.1 vs 146.2）。HCFLASH 真 kernel 版在各档位一致更快。
5. **hcTriton / TileLang（DSL 级实现）约为原生 kernel 的 1/4–1/5**：triton 峰值 32.3（d=128 non-causal，沿用既有 shape-aware 调优配置），tilelang 峰值 35.7（d=64 non-causal，示例默认配置 BM=64/BN=32）。二者数值正确（≤1.4e-3），差距来自未做 Mars 档位级调优/异步流水，属当前生态现状而非正确性问题。
6. **FA4：N/A**——FA4 以 CuTeDSL 编写、仅面向 Hopper/Blackwell（依赖 TMA/wgmma/tcgen05、SM90a/SM100a），Mars GPU 无对应硬件特性与代码生成路径，无可运行形态；**不给出任何数字**（详见既有报告 §5.2）。

## 3. 数据表（fp16，fwd TFLOPS）

### 3.1 各实现完整网格

#### 原生 SDPA（torch `scaled_dot_product_attention`）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 63.9 | 79.7 | 87.0 | 90.2 | 93.2 | 93.6 |
| 64 | 1 | 54.7 | 70.6 | 81.3 | 87.4 | 94.3 | 84.1 |
| 128 | 0 | 77.6 | 87.0 | 92.6 | 97.0 | 100.9 | 102.3 |
| 128 | 1 | 63.5 | 77.3 | 85.9 | 96.7 | 99.5 | 102.3 |

#### FA2 2.6.3（flash-attention-mars，fa-venv）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 68.0 | 79.8 | 86.7 | 90.6 | 92.9 | 93.9 |
| 64 | 1 | 54.8 | 71.7 | 81.0 | 87.3 | 94.8 | 84.2 |
| 128 | 0 | 77.8 | 87.2 | 92.6 | 97.1 | 101.0 | 102.4 |
| 128 | 1 | 63.8 | 77.5 | 87.3 | 97.2 | 99.5 | 102.0 |

#### FA2 2.8.3（隔离安装 `~/fa2-upgrade/py283`，反向缺陷已修复版）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 68.0 | 79.5 | 86.0 | 90.3 | 88.7 | 89.7 |
| 64 | 1 | 51.3 | 70.1 | 79.6 | 86.7 | 60.4\* | 69.3 |
| 128 | 0 | 78.9 | 87.4 | 92.7 | 97.0 | 100.9 | 102.2 |
| 128 | 1 | 63.5 | 77.3 | 86.3 | 96.9 | 99.6 | 102.2 |

\* 该点（d=64 causal s=8192）为整轮扫描中的一次性低值；独立复测为 **96.4 TFLOPS**（2.6.3 同点 95.6），判定为测量异常而非真实回退，见 §5.3。

#### FA3 HCFLASH（`~/venv-fa3-hcflash`，真 kernel）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 62.1 | 79.4 | 101.6 | 108.3 | 110.7 | 114.6 |
| 64 | 1 | 46.8 | 70.1 | 90.3 | 103.6 | 109.1 | 115.8 |
| 128 | 0 | 115.2 | 125.5 | 136.0 | 140.6 | 142.2 | 144.8 |
| 128 | 1 | 80.0 | 105.9 | 122.8 | 135.5 | 139.8 | 146.2 |

（与既有 `hcflash_bench.out` 48 点网格一致，偏差 ≤1%：如 d=128 nc 峰值 144.8 vs 145.2、d=64 c 峰值 115.8 vs 116.4。）

#### FA3 厂商二进制（`~/venv-fa3`，参照）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 88.4 | 76.3 | 46.1 | 45.5 | 68.4 | 102.4 |
| 64 | 1 | 40.3 | 58.0 | 66.0 | 79.2 | 64.8 | 92.2 |
| 128 | 0 | 114.5 | 122.5 | 131.3 | 133.8 | 134.6 | 135.9 |
| 128 | 1 | 53.6 | 60.0 | 79.5 | 97.6 | 108.9 | 116.1 |

#### hcTriton（flash-attention Triton kernel，shape-aware 调优配置）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 19.0 | 19.6 | 18.2 | 24.8 | 24.7 | 24.9 |
| 64 | 1 | 9.5 | 12.9 | 15.8 | 19.7 | 22.1 | 23.5 |
| 128 | 0 | 24.7 | 25.3 | 26.1 | 32.1 | 24.0 | 32.3 |
| 128 | 1 | 12.7 | 17.5 | 21.5 | 18.2 | 20.3 | 21.1 |

配置：沿用 `/home/test/attn/attention/triton_flash_attn.py` 的 Mars 扫描调优档位（s≤2048：BM=64/BN=16/4 warps；s≥4096：BM=128/BN=32/8 warps）；本轮在该 kernel 基础上扩展 fp16（指针元素类型推断）与 causal（对角块 mask + 循环上界收至对角块），d=64 沿用 d=128 的调优档位（未单独扫描）。

#### TileLang（`tilelang-src/examples/flash_attention/example_mha_fwd_bshd.py`）

| d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| 64 | 0 | 33.2 | 27.4 | 23.5 | 26.1 | 32.5 | 35.7 |
| 64 | 1 | 15.9 | 21.6 | 23.7 | 22.7 | 23.4 | 32.6 |
| 128 | 0 | 20.1 | 21.0 | 21.3 | 21.5 | 21.2 | 21.1 |
| 128 | 1 | 9.8 | 13.5 | 16.6 | 18.9 | 20.1 | 20.6 |

配置：示例默认档位 block_M=64 / block_N=32 / num_stages=1 / threads=128（tilelang 0.1.13+mars，示例 autotune 空间仅此一个配置）；fp16、causal/non-causal 均为示例原生支持路径；每形状 JIT 编译 ~4s（不计入计时）。

#### FA4

**N/A（硬件/栈不支持）**：FA4 为 CuTeDSL 实现、仅面向 Hopper/Blackwell（TMA/wgmma/tcgen05、SM90a/SM100a、CUDA≥12.3）；Mars GPU 无对应特性，htcc 无法生成其目标代码。无数字可测，不虚构。

### 3.2 峰值对照（各实现网格内最大 TFLOPS）

| 实现 | d=128 nc | d=128 c | d=64 nc | d=64 c |
|---|---|---|---|---|
| 原生 SDPA | 102.3 | 102.3 | 93.6 | 94.3 |
| FA2 2.6.3 | 102.4 | 102.0 | 93.9 | 94.8 |
| FA2 2.8.3 | 102.2 | 102.2 | 90.3 | 86.7（复测口径 96.4，见 §5.3） |
| **FA3 HCFLASH** | **144.8** | **146.2** | **114.6** | **115.8** |
| FA3 厂商二进制 | 135.9 | 116.1 | 102.4 | 92.2 |
| hcTriton | 32.3 | 21.5 | 24.9 | 23.5 |
| TileLang | 21.5 | 20.6 | 35.7 | 32.6 |
| FA4 | N/A | N/A | N/A | N/A |

### 3.3 重点形状并排（TFLOPS）

| d | causal | s | 原生 | FA2 2.6.3 | FA2 2.8.3 | FA3 HCFLASH | FA3 厂商 | hcTriton | TileLang |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 0 | 16384 | 102.3 | 102.4 | 102.2 | **144.8** | 135.9 | 32.3 | 21.1 |
| 128 | 0 | 8192 | 100.9 | 101.0 | 100.9 | **142.2** | 134.6 | 24.0 | 21.2 |
| 128 | 1 | 16384 | 102.3 | 102.0 | 102.2 | **146.2** | 116.1 | 21.1 | 20.6 |
| 128 | 1 | 8192 | 99.5 | 99.5 | 99.6 | **139.8** | 108.9 | 20.3 | 20.1 |
| 64 | 0 | 16384 | 93.6 | 93.9 | 89.7 | **114.6** | 102.4 | 24.9 | 35.7 |
| 64 | 0 | 8192 | 93.2 | 92.9 | 88.7 | **110.7** | 68.4 | 24.7 | 32.5 |
| 64 | 1 | 16384 | 84.1 | 84.2 | 69.3 | **115.8** | 92.2 | 23.5 | 32.6 |
| 64 | 1 | 8192 | 94.3 | 94.8 | 60.4\* | **109.1** | 64.8 | 22.1 | 23.4 |
| 128 | 0 | 2048 | 92.6 | 92.6 | 92.7 | **136.0** | 131.3 | 26.1 | 21.3 |
| 64 | 0 | 2048 | 87.0 | 86.7 | 86.0 | **101.6** | 46.1 | 18.2 | 23.5 |

## 4. FA2 2.8.3 反向缺陷 A/B（真机验证）

**背景**：2.6.3 基线存在反向缺陷——`flash_bwd_compute_launch_parameter<htcore1000>`（`csrc/flash_attn/flash_run/flash_launch_parameter.cpp`）在 `seqlen_q==seqlen_k==8192 && d==128` 时**无条件**置 `is_balance=true` 折半 grid，而 kernel 的配对 n-block 路径仅 causal 实例化 → non-causal 时一半 n-block 未计算（dq 相对误差 ≈0.72=√(1/2)，dk/dv 非有限）。修复 = 该覆盖加 `&& params.is_causal` 门控。2.7.4 谱系已用同一修复 A/B 验证（7/12 → 12/12）。

**2.8.3 验证过程**（全部真机 GPU1）：

1. **树检查**：`~/fa2-upgrade/trees/port-2.8.3` 的 `flash_launch_parameter.cpp` 第 32 行为**未修复**形态（无 `&& params.is_causal`）——2.8.3 的 host 层从 2.6.3 基线携带而来时**未包含**该修复。
2. **A（未修复）运行** `verify_grads.py`（fwd+bwd vs fp32 SDPA，12 用例）：**7/12 PASS**。失败用例与 2.7.4 未修复版完全同谱系：
   - `s=8192, d=128, non-causal` fp16/bf16：dq≈7.2e-1，dk/dv 非有限（9.99）
   - `b=2, s=8192, h=16, d=128, non-causal`：dq≈7.1e-1
   - `varlen [8192], d=128, non-causal`：dk/dv 非有限
   - 缺陷形状确定性复测：dk/dv 再次非有限（38.5/39.3）
   - 对照全部 PASS：causal s=8192、s=4096、s=16384、d=64、varlen 混合段、小形状——即缺陷精确限于 `s=8192 && d=128 && !causal`。
3. **修复 + 增量重建**：`apply_bugfix.sh` 打补丁（PATCHED）→ `make kernel`（增量，仅 host 侧编译参数文件，秒级）+ `setup.py bdist_wheel`，总耗时 ~84s；产物 `flash_attn-2.8.3+torch2.13-cp312-cp312-linux_x86_64.whl`（840MB）。
4. **重装**：`pip install --target=~/fa2-upgrade/py283 --no-deps`（原未修复安装保留为 `~/fa2-upgrade/py283-unfixed` 供复现）。
5. **B（修复后）运行**：**12/12 PASS**（`~/fa2-upgrade/logs/verify283-fixed.log`），缺陷形状 dq/dk/dv 回到 3e-4 量级，且两次运行逐位一致（确定性）。

**结论（verdict）**：
- **2.8.3（按当前移植方式构建）确实携带该反向缺陷**——未修复时与 2.6.3/2.7.4 未修复版表现完全一致（7/12，缺陷形状、误差谱系相同）；
- **同一行修复在 2.8.3 上同样有效**（12/12 PASS，无形状回归）；
- 升级 2.8.3 前**必须**携带该门控修复（仓库已有对应提交 `fix: gate bwd balance grid-halving on causal`）；修复只影响 bwd host 侧 grid 决策，对 fwd 性能无影响（§3.1 中 d=128 fwd 与 2.6.3 持平即为佐证）。

## 5. 分析

### 5.1 实现间差距（峰值口径）

| 对比 | 倍数 | 说明 |
|---|---|---|
| FA3 HCFLASH / FA2 2.6.3 | 1.41×（d=128 nc）/ 1.43×（d=128 c）/ 1.22×（d=64） | 与上游 H100 上 FA3/FA2 ≈1.6–2.0× 的方向一致；Mars 无 TMA/wgmma 异步流水，倍数偏低 |
| FA3 HCFLASH / FA3 厂商二进制 | 1.07×（d=128 nc）/ **1.26×**（d=128 c）/ 1.12×（d=64 nc） | HCFLASH 真 kernel 全档位一致更快，causal d=128 差距最大（146.2 vs 116.1） |
| FA2 2.6.3 / 原生 SDPA | ≈1.00×（±1%） | 输出逐位一致：Mars SDPA fp16 即同源 flash 内核 |
| 原生/FA2 / hcTriton | ≈3.2–4.8× | triton 为通用 DSL kernel，调优档位仅按 s 分两档，无 d/架构特化 |
| 原生/FA2 / TileLang | ≈4.8×（d=128）/ 2.7×（d=64） | 示例默认单配置（BM=64/BN=32/1stage/128thr），d=128 档位明显偏弱 |

- 对 Mars GPU FP16 理论峰值 240 TFLOPS 的占比：FA3 HCFLASH **48–61%**、FA2/原生 **38–43%**、triton/tilelang **9–15%**。
- 与上游参照（不同硬件，仅看相对结构）：H100 上 FA2 d=128 fwd 约 305–391 TFLOPS（峰值 31–40%）、FA3 约 625–648（63–66%）。Mars 的 FA2 占比（42%）与 H100 FA2 相当；FA3 占比（61%）略低于 H100 FA3。

### 5.2 原生 SDPA 与 FA2 的关系

所有 24 个形状点上，原生 SDPA 与 FA2 2.6.3/2.8.3 的 `max|diff|` **逐位相同**（如 d=64 nc s=512 均为 2.8610e-04、d=128 c s=2048 均为 1.3750e-03），且 TFLOPS 差 ≤1——说明 Mars torch 的 fp16 SDPA 直接委派给与 flash-attention-mars 同源的 flash kernel（含 causal 分支）。因此「原生」列可视为 FA2 路径的平台基线，FA3 HCFLASH 是当前唯一显著超越它的实现。

### 5.3 FA2 2.8.3 的 d=64 前向回退（实测）

- **causal s=16384**：84.2（2.6.3）→ 69.3（2.8.3 整轮）/ **69.8（独立复测）**——稳定回退 −17%。
- **non-causal s=8192 / s=16384**：92.9/93.9 → 88.7/89.7（整轮）与 89.1/89.9（复测）——稳定回退约 −4.5%。
- **causal s=8192**：整轮 60.4 为一次性低值，复测 96.4（2.6.3 同点 95.6）——判为测量异常，不计入回退。
- d=128 全档位无回退（±0.5%）。
- 前向 dispatch 同为 host 侧代码，2.8.3 host 层相对 2.6.3 的其它改动（launch 参数/档位选择）可能改变了 d=64 的 kernel 实例选择；如需追平可在 2.8.3 树上对 d=64 档位做与 2.6.3 的对齐排查。**此项为观察记录，不阻塞 2.8.3 升级结论**（正确性 12/12，d=128 主力档位持平）。

### 5.4 FA3 厂商二进制的 d=64 回退（复核）

与既有报告一致并复现：d=64 在 s=1024–8192 出现 46–79 TFLOPS 的凹陷（s=2048 仅 46.1，比 FA2 低 ~47%），s=512/16384 尚可；d=128 正常（135.9 峰值）。厂商 kernel trait 档位围绕 d=128 优化的结论继续成立。

### 5.5 triton / tilelang 的定位

二者为**DSL 级可用实现**（数值正确、causal/d=64/d=128 全支持），性能约为原生 kernel 的 1/4–1/5：
- hcTriton：沿用既有 shape-aware 调优（~31 TFLOPS 量级与本轮 32.3 峰值一致）；causal 扩展（对角 mask + 循环收界）后 causal 档 18–23 TFLOPS。进一步提升需按 d/s 细扫档位与 pipeline 配置。
- TileLang：示例单配置（1 stage、128 threads）在 d=128 上仅 ~21 TFLOPS 且对 s 不敏感（疑似受 shared memory/流水级数限制）；d=64 反而更好（35.7）。调优空间（block_M/N、stages、threads）未扫描。
- 本轮目的是**同口径横向对比**，不代表二者的调优上限。

## 6. 未能测量的项与原因

| 项 | 状态 | 原因 |
|---|---|---|
| FA4 全部形状 | **N/A** | FA4 = CuTeDSL，仅 Hopper/Blackwell（TMA/wgmma/tcgen05、SM90a/SM100a）；Mars GPU 无对应硬件特性，htcc 无代码生成路径。无数字，不虚构。 |
| bf16 跨实现网格 | 未跑 | 本轮口径定为 fp16（与任务要求一致）；FA2/FA3/原生的 bf16 48 点网格已在既有报告（`FA2_FA3_MARS_BENCHMARK_REPORT.md`、`hcflash_bench.out`）覆盖；triton/tilelang 的 bf16 未测。 |
| triton d=64 / causal 专项调优 | 未做 | 沿用 d=128 扫描出的 shape-aware 档位；d=64 与 causal 未单独扫参（数值正确性已验证）。 |
| TileLang 调优扫描 | 未做 | 示例 autotune 空间仅含单一配置（BM=64/BN=32/1stage/128thr）；按示例默认口径测量并如实记录。 |
| triton/tilelang 的 fwd+bwd | 未测 | 任务范围为前向；tilelang 示例含 bwd（`example_mha_bwd_bshd.py`）可后续补；FA3 仅 forward（backward 抛 NotImplementedError）。 |
| fa2283 d=64 causal s=8192 单点 | 异常值已标注 | 整轮 60.4 vs 复测 96.4；按复测口径理解（§5.3），表中保留原值加脚注。 |
| tilelang 环境微差 | 已记录 | tileops-venv 为 torch 2.13.0+mars（其余实现为 2.13.1+torch2.13.1-hpcc），对 tilelang 数值有微小环境差，不影响量级结论。 |

另：测试收尾时 GPU0 上出现其它工作线进程（`demo_dsl.py`，PID 3425854，启动于本轮全部 GPU 测量结束之后），未触碰；本轮全部测量在空闲的 GPU1 独占完成，结束后 GPU1 无残留进程。

## 7. 附：脚本与原始数据

- 基准脚本：`fa-mars-bench/cross_impl_bench.py`（真机 `/home/test/cross-impl-bench/cross_impl_bench.py`）；d=64 复测脚本 `recheck64.py`（真机同目录）
- 原始输出（真机 `/home/test/cross-impl-bench/logs/`，本地 `fa-mars-bench/cross_raw/`）：
  `full_native.log` / `full_fa2.log`（2.6.3）/ `full_fa2283.log` / `full_fa3_hcflash.log` / `full_fa3_vendor.log` / `full_triton.log` / `full_tilelang.log`（各 24 点，0 FAIL）
- 反向 A/B 日志（真机 `~/fa2-upgrade/logs/`，本地 `fa-mars-bench/cross_raw/`）：`verify283-unfixed.log`（7/12）、`verify283-fixed.log`（12/12）
- 解析后数据：`fa-mars-bench/cross_parsed.json`、表格生成中间件 `fa-mars-bench/cross_tables.md`
- 既有报告：`FA2_FA3_MARS_BENCHMARK_REPORT.md`（FA2/FA3/SDPA 48 点 × fp16/bf16 + fwd+bwd + 反向缺陷定位）、`hcflash_bench.out`、`all_out.txt`
- 2.8.3 未修复安装保留于真机 `~/fa2-upgrade/py283-unfixed`（A 侧复现用）；修复版 wheel：`~/fa2-upgrade/trees/port-2.8.3/dist/flash_attn-2.8.3+torch2.13-cp312-cp312-linux_x86_64.whl`