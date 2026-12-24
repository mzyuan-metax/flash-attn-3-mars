"""Re-measure borderline shapes FA2 vs HCFLASH (multiple repeats)."""
import math, os, statistics, sys, time, torch
_fa2_src = os.environ.get("FA2_SRC", "")
if _fa2_src:
    sys.path.insert(0, _fa2_src)
from flash_attn import flash_attn_func as fa2_func
from flash_attn_3 import flash_attn_func as hc_func

def bench(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)

torch.manual_seed(0)
for D,S,B,causal in [(64,16384,1,False),(64,16384,1,True),(64,8192,2,False),(128,16384,1,True),(128,4096,4,False)]:
    H=2048//D
    q=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16)
    k=torch.randn_like(q); v=torch.randn_like(q)
    sc=1.0/math.sqrt(D)
    fl=(2.0 if causal else 4.0)*B*H*S*S*D
    r=[]
    for rep in range(3):
        t1=bench(lambda: fa2_func(q,k,v,softmax_scale=sc,causal=causal))
        t2=bench(lambda: hc_func(q,k,v,softmax_scale=sc,causal=causal))
        r.append((fl/t1/1e12, fl/t2/1e12))
    fa2=statistics.median([x[0] for x in r]); hc=statistics.median([x[1] for x in r])
    print(f"D{D} c{int(causal)} S{S}: FA2={fa2:.1f} HCFLASH={hc:.1f} ratio={fa2/hc:.3f} (reps {[(round(a,1),round(b,1)) for a,b in r]})", flush=True)
    del q,k,v; torch.cuda.empty_cache()
