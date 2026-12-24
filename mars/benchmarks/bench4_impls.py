"""4-impl comparison grid: fa2 (tuned), sdpa (torch), fa3-hcflash (our fa3-mars), fa3-vendor.
Run one impl per invocation (venv differs): --impl fa2|sdpa|fa3hc|fa3vendor|fa3self --out FILE"""
import argparse, json, math, os, statistics, sys, time
import torch

def bench(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.impl == "fa2":
        if os.environ.get("FA2_SRC"):
            sys.path.insert(0, os.environ["FA2_SRC"])
        from flash_attn import flash_attn_func as fn_impl
        call = lambda q,k,v,causal,sc: fn_impl(q,k,v,softmax_scale=sc,causal=causal)
    elif a.impl == "sdpa":
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        call = lambda q,k,v,causal,sc: sdpa(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                            is_causal=causal,scale=sc).transpose(1,2)
    elif a.impl == "fa3self":
        # Self-built FA3: FA3 public API package (e.g. v3.0.0 line) over self-compiled FA2 kernels
        from flash_attn_3 import flash_attn_func as fn3
        call = lambda q,k,v,causal,sc: fn3(q,k,v,softmax_scale=sc,causal=causal)
    elif a.impl == "fa3hc":
        from flash_attn_3 import flash_attn_func as fn3
        call = lambda q,k,v,causal,sc: fn3(q,k,v,softmax_scale=sc,causal=causal)
    else:
        from flash_attn_3 import flash_attn_func as fn3
        call = lambda q,k,v,causal,sc: fn3(q,k,v,softmax_scale=sc,causal=causal)

    rows=[]
    torch.manual_seed(0)
    for D in (64,128):
        H=2048//D
        for S,B in [(512,32),(1024,16),(2048,8),(4096,4),(8192,2),(16384,1)]:
            for causal in (False,True):
                q=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16)
                k=torch.randn_like(q); v=torch.randn_like(q)
                sc=1.0/math.sqrt(D)
                t=bench(lambda: call(q,k,v,causal,sc))
                fl=(2.0 if causal else 4.0)*B*H*S*S*D
                tf=fl/t/1e12
                rows.append({"impl":a.impl,"D":D,"causal":int(causal),"S":S,"tf":round(tf,2)})
                print(f"{a.impl} D{D} c{int(causal)} S{S}: {tf:.1f}", flush=True)
                del q,k,v; torch.cuda.empty_cache()
    if a.out:
        with open(a.out,"w") as f:
            for r in rows: f.write(json.dumps(r)+"\n")

if __name__ == "__main__":
    main()
