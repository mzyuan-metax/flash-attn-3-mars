# PORT-DIFF — flash-attn-3-mars 相对上游差异说明

> 上游参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) 的 FlashAttention-3 API。
> GPU 泛称 Mars GPU；架构编号 `htcore1000` 为平台技术口径。

## 1. 与上游源码的关系（重要）

- 上游 FlashAttention-3 的 CUDA 内核（`hopper/` 目录，CuTe + SM90 `wgmma` / TMA / cluster / mbarrier / PDL / FP8）
  与 Mars GPU 的 htcore 指令集**架构性不兼容**（曾做 3 轮构建验证，编译器内联汇编约束与 Hopper 专属指令层
  均无法落地；SDK cute 的 SM90 头文件也被 `CUTE_ARCH_MMA_SM90A_ENABLED` 门控关闭）。
- 因此本仓**不是**对上游 `hopper/` 内核的逐行移植，而是：**自实现 FA3 公共 API（纯 Python）+
  绑定 Mars SDK 正式发行的 HCFLASH 原生注意力内核库**（`libhcFlashAttn.so`）。
- 厂商预编译的 FA3 二进制（`flash_attn_3_cuda.so`）**不被本仓使用**（仅作行为/报错契约参照与性能对比基线）。

## 2. 代码组成与文件

| 文件 | 内容 | 与上游对应 |
|---|---|---|
| `flash_attn_3/flash_attn_interface.py` | 6 个公共函数 + `FlashAttnFunc` autograd Function + 路由 + 门控 | 签名/关键字/默认值/文档字符串与上游 FA3 对齐；路由改为 HCFLASH C API |
| `flash_attn_3/_hcflash.py` | ctypes C API 绑定（Tensor 封装、extend 参数、库加载、lse 布局转换、head-dim 8 倍数零填充、GQA group-reduce） | **新增**（替代上游 C++/CUDA 扩展 `flash_attn_3_cuda`） |
| `flash_attn_interface.py` | 顶层 re-export shim | 对齐厂商包顶层文件结构 |
| `setup.py` | 纯 Python `py3-none-any` wheel 打包（版本戳 env 可覆盖） | 替代上游重型 nvcc/CUTLASS 构建脚本（上游要求 CUDA≥12.3 且离线会联网下载 nvcc） |

## 3. 行为差异表（有意超集与有意纠正）

完整逐项表见 [AGENTS.md](../../AGENTS.md) §5.2，摘要：

| 项 | 厂商参照 / 上游 | 本包 |
|---|---|---|
| 反向传播 | 厂商在此平台 forward-only | **实装**（超集，真卡 32/32 PASS） |
| `flash_attn_combine` | 厂商抛 NotImplementedError | **实装**（纯 torch，超集） |
| `softcap` | 厂商该构建输出损坏 | tanh-cap 语义，fp32 参考验证正确 |
| kvcache k/v append | 厂商忽略 k/v | 原地写入 cache 并参与注意力 |
| `seqused_q` / `cache_leftpad` | 厂商静默 NaN / 死参数 | 显式 `NotImplementedError`（安全优先） |
| kvcache split-KV | 厂商支持 | 实装（`num_splits` 1..128 / 0 启发式，fp32 accum 真值，无硬件 trap） |
| 调度参数（attention_chunk 等） | 接受并忽略 | 接受并忽略（一致） |
