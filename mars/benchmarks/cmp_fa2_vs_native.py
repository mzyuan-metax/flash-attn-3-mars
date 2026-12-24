"""FA2-Mars (dispatch-tuned) vs native SDPA (torch) vs vendor FA3 binary.

Upstream-compatible grid: d=64/128, hidden=2048, s=512..16384, b=16384/s,
causal on/off, fp16. Reports TFLOPS for each impl + deltas.
"""
import argparse, json, math, os, statistics, sys, time
import torch

def bench(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="fa2")  # fa2 | sdpa | fa3
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.impl == "fa2":
        _fa2_src = os.environ.get("FA2_SRC", "")
        if _fa2_src:
            sys.path.insert(0, _fa2_src)
        from flash_attn import flash_attn_func as f
    elif a.impl == "fa3":
        from flash_attn_3 import flash_attn_func as f
    else:
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        f = None

    rows = []
    for D in (64, 128):
        H = 2048 // D
        for S, B in [(512, 32), (1024, 16), (2048, 8), (4096, 4), (8192, 2), (16384, 1)]:
            for causal in (False, True):
                q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
                k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
                v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
                scale = 1.0 / math.sqrt(D)
                if a.impl == "sdpa":
                    fn = lambda: sdpa(q.transpose(1, 2), k.transpose(1, 2),
                                      v.transpose(1, 2), is_causal=causal,
                                      scale=scale).transpose(1, 2)
                else:
                    fn = lambda: f(q, k, v, softmax_scale=scale, causal=causal)
                t = bench(fn)
                fl = (2.0 if causal else 4.0) * B * H * S * S * D
                tf = fl / t / 1e12
                rows.append({"impl": a.impl, "D": D, "causal": int(causal), "S": S,
                             "tf": round(tf, 2)})
                print(f"{a.impl} D{D} c{int(causal)} S{S}: {tf:.1f} TFLOPS", flush=True)
                del q, k, v; torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as fp:
            for r in rows:
                fp.write(json.dumps(r) + "\n")
        print("wrote", a.out, len(rows), "rows", flush=True)

if __name__ == "__main__":
    main()
