# KNOWN-ISSUES — flash-attn-3-mars 已知问题与规避

> 与「不支持项」（能力缺口，见 `../reports/` 清单）分开；含厂商参照实现的缺陷对照。GPU 泛称 Mars GPU。

### 1. 厂商参照二进制的已知缺陷（本包有意纠正/规避）【本包已规避/纠正】
- **现象与根因**：
  - 参照 wheel 的 `softcap` 输出损坏（绑定层问题，与 fp32 tanh-cap 参考不符）；
  - 参照 wheel 的 `with_kvcache(k, v)` 忽略传入的 k/v（不写入 cache，也不参与注意力）；
  - 参照 wheel 的 varlen `seqused_q` 输出静默 NaN。
- **本包处理**：`softcap` 按文档 tanh-cap 语义（实测 max|diff| 9.9e-4）；k/v 原地写入 cache 并参与注意力
  （写入区 diff=0.0）；`seqused_q` 显式抛 `NotImplementedError`（拒绝静默错误）。
- **影响版本**：厂商 `flash_attn_3` 参照二进制（0.3.0 系）。**是否上游缺陷**：是（参照实现绑定层缺陷）。**状态**：本包已纠正/规避。

### 2. `get_scheduler_metadata` 不支持【已规避（明确报错）】
- **现象**：调用抛 `NotImplementedError`（文案与厂商参照一致）。
- **根因**：HCFLASH C API 未导出 scheduler metadata 入口。
- **规避**：本包 `num_splits` 等调度面参数由内部默认处理（kvcache split-KV 可传 `num_splits`），
  调用方无需预取 scheduler metadata。**是否上游缺陷**：否（C API 能力边界）。**状态**：已规避。

### 3. GQA/MQA 反向显存峰值略高【已规避】
- **现象**：大 head 比 GQA 反向时，dk/dv 中间缓冲按 `h_q` 头分配。
- **根因**：HCFLASH C API 约定 dk/dv 按 query 头写出，由调用方做 group-reduce。
- **规避**：后端已内建 group-reduce 到 `h_k`（数值正确 ≤9.7e-4），仅临时显存开销略增。
- **影响版本**：v3.0.0-hcflash / v3.1.0。**状态**：已规避。

### 4. 首次调用加载耗时与 1.5GB 库映射【已知行为】
- **现象**：首次调用 `flash_attn_func` 时进程需数秒加载 `libhcFlashAttn.so`。
- **根因**：进程级懒加载大体积动态库（内核全实例化内嵌）。
- **规避**：无需处理（每进程只加载一次）；多进程服务每个 worker 各自加载。
- **状态**：已知行为（非缺陷）。

### 5. dense/varlen `num_splits` 为 no-op【已记录】
- **现象**：dense/varlen 传入 `num_splits>1` 不改变输出或拆分行为。
- **根因**：C API `mha_fwd`/`mha_varlen_fwd` 内部强制 num_splits=1；厂商参照实现表现亦相同。
- **规避**：使用 `flash_attn_with_kvcache`（支持 1..128 与 0 启发式，返回真实 fp32 accumulator）或用 `flash_attn_combine`。
- **是否上游缺陷**：与参照行为一致。**状态**：已记录（API 语义对齐）。
