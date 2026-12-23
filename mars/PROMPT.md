# flash-attn-3-mars 安装与运行提示词

> 结构化提示词：环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 仓库维护约定与真机细节见 [AGENTS.md](../../AGENTS.md)。

## 1. 环境检测

```bash
python3 --version                 # 需 ≥ 3.8
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# Mars HTHPCC 环境：torch 为 Mars 构建（torch.cuda 映射 hc_runtime）；
# 确认 SDK HCFLASH 组件存在：
ls /opt/hpcc/lib/libhcFlashAttn.so   # 或对应 SDK 安装路径
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/flash-attn-3-mars.git
cd flash-attn-3-mars
```

## 3. 编译

纯 Python 包，无自有编译扩展（内核来自 SDK HCFLASH 库，ctypes 直绑）：

```bash
python3 -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
```

## 4. 安装

```bash
bash mars/scripts/install_deps.sh        # 依赖（离线感知：优先本地 wheelhouse）
python3 -m pip install --no-index dist/flash_attn_3-*.whl
```

## 5. 运行 Demo

```bash
python3 mars/tests/fa3_e2e.py            # 端到端正确性（vs fp32 精确参考）
python3 mars/tests/fa3_backward.py       # 反向梯度矩阵（vs fp32 autograd 参考）
python3 mars/tests/fa3_error_parity.py   # 报错契约比对
python3 - <<'EOF'
import torch
from flash_attn_3 import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
print(out.shape, lse.shape)   # 预期 [1,128,8,64] [1,8,128]
EOF
```

测试条件：Mars GPU 真卡；HCFLASH 库随 HTHPCC SDK 提供。
