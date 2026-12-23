# Rust 性能实证：Rust host 绑定 vs Python ctypes（Mars GPU 实测）

> 结论先行：**Rust 不能提升 kernel 性能**（宿主语言只影响 µs 级 dispatch；
> kernel 时间由 device 侧决定）。本页给出真机对比数据，数据来源可复现脚本
> `rust-hcflash-host/src/main.rs`。

## 测量方法

- 机器/环境：Mars GPU，HPCC SDK，`libhcFlashAttn.so`（HCFLASH 原生内核）
- 形状：B=4, S=4096, H=16, D=128, fp16（4·b·s²·heads·d = 2.199e12 FLOP）
- 两者调用**同一个 C API**（`mha_fwd`），唯一差异是 host 语言：
  - Rust：`rustc --edition 2021 -O` 编译的 host FFI（`extern "C"` 声明 + `hcMalloc`/`make_tensor4d`/`mha_fwd`/`hcStreamSynchronize`）
  - Python：`flash_attn_3`（ctypes 直绑同一 C API）
- 计时：warmup 2–3 次 + `synchronize` + `perf_counter`/`Instant`，20 次/轮 ×3 轮

## 结果

| host 层 | ms/iter（3 轮） | TFLOPS |
|---|---|---|
| Rust direct C API | 3.850 / 3.850 / 3.850 | 141.9 / 141.8 / 141.9 |
| Python ctypes | 3.893 / 3.904 / 3.904 | 141.2 / 140.8 / 140.8 |

- 差异约 **0.8%**（在测量噪声内）；Rust 没有改变任何 kernel 计算。
- 该形状下 HCFLASH 内核本身能达到 145 TFLOPS 级（见 `hcflash_bench.out` 的 s=16384 峰值），
  此处 141.9 是 20 次平均口径。

## 工具链证据

- Mars 上 `which rustc cargo` 为空（无 Rust 工具链）。
- rustc 1.100.1 `--print target-list` 共 332 个目标，**无 Mars/htcore 目标** → 不能生成 htcore 设备码。
- 设备编译器是 htcc（`-x hpcc`）；stub/内建函数绑定（wmma/`__builtin_htc_*`）均无 Rust 版本。

## 结论

- 提升性能的正确方向是 **device 侧 kernel 优化**（异步流水、寄存器双缓冲、更大 tile、
  减少同步）或使用厂商原生内核（HCFLASH）。
- Rust 仅适用于 host 侧包装（若团队偏好 Rust），不改变 kernel 吞吐；且需自行维护
  FFI 声明与构建链（Mars 无 Rust 工具链 → 需交叉编译/自带 std，本实验即用本地 rustc
  动态链接 + rpath 方案，在 Mars 上跑通）。
