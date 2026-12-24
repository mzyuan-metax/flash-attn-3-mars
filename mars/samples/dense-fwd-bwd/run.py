"""Demo: FA3-Mars dense forward (causal + lse) and backward vs fp32 reference."""
import math, torch
from flash_attn_3 import flash_attn_func
torch.manual_seed(0)
B, S, H, D = 2, 1024, 8, 128
q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
g = torch.randn_like(out)
out.backward(g)
print(f"out shape      : {tuple(out.shape)}  lse shape={tuple(lse.shape)}")
print(f"q.grad shape   : {tuple(q.grad.shape)} finite={bool(torch.isfinite(q.grad).all())}")
qf = q.detach().float().requires_grad_(True)
kf = k.detach().float().requires_grad_(True)
vf = v.detach().float().requires_grad_(True)
s = torch.einsum("bqhd,bkhd->bhqk", qf, kf) * (1.0 / math.sqrt(D))
qi = torch.arange(S, device="cuda")[:, None]; ki = torch.arange(S, device="cuda")[None, :]
s = s.masked_fill(ki > qi, float("-inf"))
ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), vf)
ref.backward(g.float())
def rel(a, b):
    return ((a.float() - b.float()).norm() / max(b.float().norm().item(), 1e-30)).item()
eo, eq, ek, ev = rel(out, ref), rel(q.grad, qf.grad), rel(k.grad, kf.grad), rel(v.grad, vf.grad)
print(f"rel err: out={eo:.2e} dq={eq:.2e} dk={ek:.2e} dv={ev:.2e}")
print("PASS" if max(eo, eq, ek, ev) < 5e-3 else "FAIL")
