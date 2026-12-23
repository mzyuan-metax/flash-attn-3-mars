# Error-behavior parity capture: run in both the package under test and the
# reference build; outputs must match (exception type + message).
import json
import sys

import torch

import flash_attn_3
from flash_attn_3 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    flash_attn_combine,
    get_scheduler_metadata,
)

DEV = "cuda"
torch.manual_seed(0)
B, S, H, HK, D = 2, 32, 8, 2, 64
q = torch.randn(B, S, H, D, dtype=torch.float16, device=DEV)
k = torch.randn(B, S, HK, D, dtype=torch.float16, device=DEV)
v = torch.randn(B, S, HK, D, dtype=torch.float16, device=DEV)
cu = torch.tensor([0, 20, 32], dtype=torch.int32, device=DEV)
qq = torch.randn(32, H, D, dtype=torch.float16, device=DEV)
kk = torch.randn(32, HK, D, dtype=torch.float16, device=DEV)
vv = torch.randn(32, HK, D, dtype=torch.float16, device=DEV)
kc = torch.randn(1, 32, HK, D, dtype=torch.float16, device=DEV)
vc = torch.randn(1, 32, HK, D, dtype=torch.float16, device=DEV)
qd1 = torch.randn(1, 1, H, D, dtype=torch.float16, device=DEV)


def capture(fn):
    try:
        r = fn()
        return {"raised": False, "result": f"ok shape={tuple(r.shape) if torch.is_tensor(r) else type(r).__name__}"}
    except Exception as e:
        return {"raised": True, "type": type(e).__name__, "msg": str(e)}


cases = {}
# fp8 gate
try:
    q8 = q.to(torch.float8_e4m3fn)
    cases["fp8_input"] = capture(lambda: flash_attn_func(q8, q8.to(torch.float8_e4m3fn), q8.to(torch.float8_e4m3fn)))
except Exception as e:
    cases["fp8_input"] = {"raised": True, "type": type(e).__name__, "msg": f"setup: {e}"}
cases["fp8_input_descale"] = capture(lambda: flash_attn_func(
    q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn),
    q_descale=torch.tensor([1.0], device=DEV),
    k_descale=torch.tensor([1.0], device=DEV),
    v_descale=torch.tensor([1.0], device=DEV)))
# qv gate
cases["qv_d64"] = capture(lambda: flash_attn_func(q, k, v, qv=torch.randn(B, S, H, D, dtype=torch.float16, device=DEV)))
# backward
def _bwd():
    qg = q.clone().requires_grad_(True)
    o = flash_attn_func(qg, k, v)
    o.sum().backward()
    return o
cases["backward_dense"] = capture(_bwd)
def _bwd_varlen():
    qg = qq.clone().requires_grad_(True)
    o = flash_attn_varlen_func(qg, kk, vv, cu, cu, 20, 20)
    o.sum().backward()
    return o
cases["backward_varlen"] = capture(_bwd_varlen)
# combine / scheduler
cases["combine"] = capture(lambda: flash_attn_combine(
    torch.randn(2, B, 1, H, D, device=DEV), torch.randn(2, B, H, 1, device=DEV)))
cases["scheduler_metadata"] = capture(lambda: get_scheduler_metadata(
    2, 1, 32, 8, 2, 64, torch.tensor([32, 32], dtype=torch.int32, device=DEV)))
# seqused_q (FA2 backend gap)
cases["varlen_seqused_q"] = capture(lambda: flash_attn_varlen_func(
    qq, kk, vv, cu, cu, 20, 20, seqused_q=torch.tensor([20, 12], dtype=torch.int32, device=DEV)))
# with_kvcache varlen-decode surface
cases["kvcache_cu_seqlens_q"] = capture(lambda: flash_attn_with_kvcache(
    qd1, kc, vc, cache_seqlens=16,
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=DEV)))
# int64 cache_seqlens
cases["kvcache_int64_cs"] = capture(lambda: flash_attn_with_kvcache(
    qd1, kc, vc, cache_seqlens=torch.tensor([16], dtype=torch.int64, device=DEV)))
# rotary without k/v (FA2 requires k/v when rotary is given; same rule as reference)
cases["kvcache_rotary_no_kv"] = capture(lambda: flash_attn_with_kvcache(
    qd1, kc, vc, cache_seqlens=16,
    rotary_cos=torch.randn(64, 32, dtype=torch.float16, device=DEV),
    rotary_sin=torch.randn(64, 32, dtype=torch.float16, device=DEV)))

print(json.dumps({"version": flash_attn_3.__version__, "cases": cases}, indent=2, ensure_ascii=False))