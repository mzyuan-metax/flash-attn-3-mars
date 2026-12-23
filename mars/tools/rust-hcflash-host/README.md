# rust-hcflash-host — Rust 能否提升 HCCLASH/FA4 性能的实证

对「Rust 能否提升 HCFLASH / FA4 性能」的实验与结论。

## 结论（实测支撑）

**Rust 不能提升 kernel 性能。** 瓶颈在 device 侧（htcore 16×16×16 MMA 指令吞吐、
shared memory 带宽/占用、流水深度），宿主语言（Python ctypes / C / Rust）只影响
host 侧 dispatch 开销（µs 级），相对 ms 级 kernel 时间可忽略。

### 实测对比（Mars GPU，B=4 S=4096 H=16 D=128 fp16，mha_fwd，20 次/轮 ×3 轮）

| host 层 | 每轮 ms/iter | TFLOPS |
|---|---|---|
| Rust 直接调用 C API（`hcflash-host-bench`） | 3.850 / 3.850 / 3.850 | 141.9 / 141.8 / 141.9 |
| Python ctypes（flash_attn_3 路径） | 3.893 / 3.904 / 3.904 | 141.2 / 140.8 / 140.8 |

两者差 ~0.8%（在测量噪声内），调用的是**同一个 SDK 内核**（libhcFlashAttn.so）。
Rust 侧没有 kernel 变化，只是 host 语言不同。

### 工具链事实（真机核实）

- Mars 设备编译器是 **htcc**（LLVM，`-x hpcc`）；**无 rustc/cargo**（真机 `which` 为空）。
- rustc 的 target-list（332 个）中**没有 Mars/htcore 目标**——Rust 无法生成 htcore 设备码；
  即便有，也需为 `__builtin_htc_mma_*` / wmma 写 Rust intrinsic 绑定、重写 hctlass/cute 模板库。
- 本仓库的 Rust 程序是用 rustc 1.100.1（x86_64）编译的 **host 侧 FFI 绑定**，
  动态链接 `libhcFlashAttn.so` + `libhcruntime.so`，在 Mars 上运行通过。

## 实现

`src/main.rs`：纯 Rust（无第三方 crate）的 host 绑定：
- `extern "C"` 声明 `mha_fwd` / `make_tensor4d` / `release_tensor` / `compute_num_splits` / `hcMalloc` / `hcMemset` / `hcStreamCreate` / `hcStreamSynchronize`；
- 用 `hcMalloc` 分配 Q/K/V/O/LSE 设备缓冲，`make_tensor4d` 构造 Tensor_t，判 `mha_fwd`，
  用 `Instant` 计时，`hcStreamSynchronize` 后算 TFLOPS。

构建（本地）：
```bash
rustc --edition 2021 -O src/main.rs -L stub -l hcFlashAttn \
      -C link-arg=-Wl,-rpath,/opt/hpcc/lib \
      -C link-arg=-L/opt/hpcc/lib -C link-arg=-l:libhcruntime.so
```
运行（Mars）：`LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 ./main`

## 相关文档

- `FA4_STANDALONE_AND_RUST_ANALYSIS.md`（设计/分析层面的 Rust 结论）
- 仓库 `flash-attn-3-mars` / `flash-attention-mars` 的 `mars/reports/`
