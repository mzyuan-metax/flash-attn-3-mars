# QUICK_START — flash-attn-3-mars 构建 / 验证 / 运行（详细）

> 根 `README.md` 的 Build / Verification / Run 三节只保留可直接复制的代码块；详细步骤在此。
> 环境口径见 [ENV.md](ENV.md)，架构与约束见 [AGENTS.md](../AGENTS.md)，性能见 [PERF.md](PERF.md)。

## 0. 前置

- **硬件**：Mars GPU（`ht-smi` 确认所选卡无外部进程）。
- **软件**：HTHPCC SDK（含 HCFLASH 组件：`/opt/hpcc/lib/libhcFlashAttn.so` 与 `libhcFlashAttn` 依赖库）；
  Python ≥ 3.8 + Mars 版 PyTorch（`torch.cuda` 映射 `hc_runtime`）。
- **不需要 C++/CUDA 编译器**：本包是纯 Python 包，内核由 SDK HCFLASH 库提供（ctypes 直绑）。

## 1. 构建（纯 Python wheel）

```bash
bash mars/scripts/install_deps.sh [wheelhouse目录]
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
# 产物：dist/flash_attn_3-<版本>-py3-none-any.whl
```

版本戳可用环境变量覆盖：`FA3_WHEEL_VERSION` 整体指定，或 `MARS_HPCC_VERSION` /
`FA3_TORCH_VERSION` 分量指定（默认 `3.1.0+mars<SDK版本>torch<torch主版本>`）。

## 2. 安装与隔离环境搭建

若目标机器已有一个装好 Mars torch 的 venv（记为 `$BASE_VENV`），推荐用 `.pth` 桥接出干净的隔离环境：

```bash
$BASE_VENV/bin/python -m venv --system-site-packages ~/venv-fa3-mars
echo "$BASE_VENV/lib/python3.12/site-packages" > \
  ~/venv-fa3-mars/lib/python3.12/site-packages/_base_venv.pth
~/venv-fa3-mars/bin/python -m pip install --no-index dist/flash_attn_3-*.whl
```

运行前设置动态库搜索路径（torch 依赖 `libmpi.so.40` 等，HCFLASH 依赖 SDK 运行时库）：

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$BASE_VENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
```

## 3. 验证

```bash
python mars/tests/fa3_e2e.py            # 端到端 32 项（vs fp32 精确参考）→ 32/32 PASS
python mars/tests/fa3_backward.py       # 反向梯度矩阵 32 项（vs fp32 autograd）→ 32/32 PASS
python mars/tests/fa3_error_parity.py   # 报错契约捕获（可用 --dump/--compare 与参照环境比对）
python mars/samples/dense-fwd-bwd/run.py # 单案例 Demo（预期末行 PASS）
```

## 4. 运行（Demo）

```bash
python - <<'EOF'
import torch
from flash_attn_3 import flash_attn_func
q = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.float16)
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
print(out.shape, lse.shape)   # [1,128,8,64] [1,8,128]
EOF
```

## 5. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 首次调用抛 `ImportError`（提示 libhcFlashAttn） | SDK 的 HCFLASH 组件未安装或不在库路径；确认 `/opt/hpcc/lib/libhcFlashAttn.so` 存在，必要时设 `HCFLASH_LIB` 指向完整路径 |
| `libmpi.so.40` 找不到 | `LD_LIBRARY_PATH` 未含 `/opt/hpcc/ompi/lib` |
| 首次调用耗时数秒 | HCFLASH 动态库体积大（~1.5GB），进程级懒加载，后续调用不再加载 |
| `get_scheduler_metadata` 抛 NotImplementedError | C API 无对应入口（与厂商参照实现文案一致） |
| `softcap` 结果与厂商二进制不同 | 厂商 wheel 的 softcap 绑定层输出损坏；本包实现文档的 tanh-cap 语义并已对拍验证 |
