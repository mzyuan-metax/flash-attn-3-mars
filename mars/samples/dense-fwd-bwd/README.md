# dense-fwd-bwd Demo

最小示例：batch=2、seqlen=1024、heads=8、head_dim=128、fp16、causal=True，取 `(out, lse)` 并反向，
与 fp32 精确参考对拍（验证 HCFLASH 后端的 fwd + lse + bwd 全链路）。

## 运行

```bash
python mars/samples/dense-fwd-bwd/run.py
```

## 预期输出

见 [`result.txt`](result.txt)（真机实测）：out `(2, 1024, 8, 128)`、lse `(2, 8, 1024)`，梯度有限，
out/dq/dk/dv 相对误差 `2.50e-04 ~ 3.10e-04`，末行 `PASS`。
