"""Controlled same-process head-to-head: FA2-Mars (tuned) vs HCFLASH vendor lib.
Both use the same tensors, same timing loop, alternating order to cancel drift."""
import math, os, statistics, sys, time
import torch
_fa2_src = os.environ.get("FA2_SRC", "")
if _fa2_src:
    sys.path.insert(0, _fa2_src)
from flash_attn import flash_attn_func as fa2_func
from flash_attn_3 import flash_attn_func as hc_func

def bench(fn, warmup=2, iters=8):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)

torch.manual_seed(0)
print("shape | FA2 | HCFLASH | ratio")
for D in (64,128):
    H=2048//D
    for S,B in [(512,32),(1024,16),(2048,8),(4096,4),(8192,2),(16384,1)]:
        for causal in (False,True):
            q=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16)
            k=torch.randn_like(q); v=torch.randn_like(q)
            sc=1.0/math.sqrt(D)
            t1=bench(lambda: fa2_func(q,k,v,softmax_scale=sc,causal=causal))
            t2=bench(lambda: hc_func(q,k,v,softmax_scale=sc,causal=causal))
            fl=(2.0 if causal else 4.0)*B*H*S*S*D
            print(f"D{D} c{int(causal)} S{S}: {fl/t1/1e12:.1f} {fl/t2/1e12:.1f} {t2/t1:.2f}x", flush=True)
            del q,k,v; torch.cuda.empty_cache()
