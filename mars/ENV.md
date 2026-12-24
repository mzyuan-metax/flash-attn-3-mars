# ENV — flash-attn-3-mars 离线真机环境快照

> 真卡机环境口径，供运行与构建复现直接对照。**不含内网 IP、凭据、SSH 密码**。
> GPU 泛称 Mars GPU；架构编号 `htcore1000` 为平台技术口径。

## 1. 硬件 / 架构

| 项 | 值 |
|---|---|
| GPU | Mars GPU（htcore 架构，warp = 64 lane；`htcore1000` / `htcore1500` 内核均在 HCFLASH 库内） |
| 卡数 | 2（单卡测试用 `CUDA_VISIBLE_DEVICES` 指定空闲卡） |
| 显存 | 64 GB HBM2e / 卡 |
| 共享纪律 | 测试前 `ht-smi` 确认 Process 段无外部负载；测试毕释放自身进程（禁 `pkill -f`） |

## 2. SDK / 运行时组件

| 项 | 路径 / 说明 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（构建基线 3.10.2.6；最低约束 `HTHPCC SDK ≥ 3.10.2.6`） |
| HCFLASH 内核库 | `/opt/hpcc/lib/libhcFlashAttn.so`（HCFLASH 2.0.0，torch 无关 `extern "C"` C API，随 SDK hcflashattn 包分发） |
| C API 头文件 | `/opt/hpcc/include/flash_attn/flash_attn.h` |
| 运行依赖库 | `/opt/hpcc/lib`（`hc_runtime`、`hcblas` 等）、`/opt/hpcc/ompi/lib`（`libmpi.so.40`） |

## 3. Python 环境

| 项 | 值 |
|---|---|
| Python | ≥ 3.8（真机 cp312） |
| torch | 2.13（Mars HTHPCC 构建，`torch.cuda` 映射 `hc_runtime`） |
| 打包 | setuptools（纯 Python `py3-none-any` wheel，无编译扩展） |
| 隔离环境做法 | 以带 torch 的 venv 为基底 `python -m venv --system-site-packages`，并用 `.pth` 指向基底 `site-packages`（见 `QUICK_START.md` §2） |

## 4. 环境变量

```bash
# 库搜索路径（HCFLASH 依赖 SDK 运行时；torch 依赖 ompi 与 torch/lib）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:<venv>/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=<空闲卡序号>
# 可选：显式指定 HCFLASH 库路径（默认按 HCFLASH_LIB → LD_LIBRARY_PATH → /opt/hpcc/lib{,64} 查找）
# export HCFLASH_LIB=/opt/hpcc/lib/libhcFlashAttn.so
```

## 5. 依赖与 wheelhouse

- 依赖单一事实源：[requirements.txt](requirements.txt)；安装脚本：[scripts/install_deps.sh](scripts/install_deps.sh)
  （传入本地 wheelhouse 目录即走 `--no-index --find-links` 离线安装）。
- `libhcFlashAttn.so` 为 SDK 组件，不写入 `install_requires`（保证 `--no-index` 安装），缺失时首次调用给出明确 ImportError。
