# samples/ — Demo 案例总述

| 案例 | 说明 | 运行 |
|---|---|---|
| [dense-fwd-bwd/](dense-fwd-bwd/) | dense 注意力前向（causal + LSE）+ 反向梯度，fp32 参考对拍 | `python mars/samples/dense-fwd-bwd/run.py` |

前置：已安装本包 wheel，且已配置 `LD_LIBRARY_PATH`（见 `../QUICK_START.md`）；`CUDA_VISIBLE_DEVICES` 指定空闲卡。
