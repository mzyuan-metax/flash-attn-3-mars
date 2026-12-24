"""Benchmark flash-attn-3-mars (pure-Python FA3 API adapter over FA2 hpcc).
Same grid as fa_full_bench.py: fwd TFLOPS = 4*b*s^2*heads*d/t (causal halved).
Also correctness vs fp32 SDPA."""
import math, time, sys
import torch
from flash_attn_3 import flash_attn_func

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3

shapes = [(32,512),(16,1024),(8,2048),(4,4096),(2,8192),(1,16384)]
dims = [64, 128]
dts = [torch.float16, torch.bfloat16]
torch.manual_seed(0)
print("=== fa3_mars (flash-attn-3-mars pure-Python adapter) ===", flush=True)
for dt in dts:
    for d in dims:
        heads = 2048 // d
        for causal in (False, True):
            for b, s in shapes:
                try:
                    q = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    k = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    v = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    out = flash_attn_func(q, k, v, causal=causal); torch.cuda.synchronize()
                    # correctness vs fp32 SDPA
                    qr=q.float().requires_grad_(False); kr=k.float(); vr=v.float()
                    ref=torch.nn.functional.scaled_dot_product_attention(qr.transpose(1,2),kr.transpose(1,2),vr.transpose(1,2),is_causal=causal).transpose(1,2)
                    md=(out.float()-ref.float()).abs().max().item()
                    it = 6 if s >= 8192 else 12
                    ms = bench(lambda: flash_attn_func(q, k, v, causal=causal), it, 2)
                    fl = 4*b*s*s*heads*d//(2 if causal else 1)
                    print(f"dt={str(dt).split('.')[-1]} d={d} causal={int(causal)} b={b} s={s} ms={ms:.3f} TF={fl/ms/1e9:.1f} maxdiff={md:.4f}", flush=True)
                    del q,k,v,out,qr,kr,vr,ref
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"dt={str(dt).split('.')[-1]} d={d} causal={int(causal)} b={b} s={s} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
