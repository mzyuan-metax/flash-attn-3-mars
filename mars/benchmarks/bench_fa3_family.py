"""Forward benchmark for the README family comparisons on Mars GPU.

Run one implementation per process (set PYTHONPATH to select which flash_attn /
flash_attn_3 / flash_attn_4_mars package is imported).

Usage:
  python bench_readme_family.py --impl fa2_mars --out fa2_mars.jsonl
Supported --impl:
  fa2_mars | fa2_283 | fa2_native | torch_sdpa
  fa3_mars | fa3_native | fa3_api_fa2
  fa4_mars | fa4_api_proto
Grid: fp16, hidden=2048 (heads=2048/d), head_dim 64/128, batch=16384/seqlen,
causal on/off; seqlen 512..16384 (use --max-s 8192 for the FA4 family grid).
"""
import argparse, json, math, os, statistics, sys, time
import torch

def bench(fn, w=3, it=10):
    for _ in range(w):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-s", type=int, default=16384)
    a = ap.parse_args()
    name = a.impl

    if name == "torch_sdpa":
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        call = lambda q, k, v, c, sc: sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          is_causal=c, scale=sc).transpose(1, 2)
    elif name.startswith("fa4"):
        from flash_attn_4_mars import flash_attn_func
        call = lambda q, k, v, c, sc: flash_attn_func(q, k, v, softmax_scale=sc, causal=c)
    elif name.startswith("fa3"):
        from flash_attn_3 import flash_attn_func
        call = lambda q, k, v, c, sc: flash_attn_func(q, k, v, softmax_scale=sc, causal=c)
    else:
        import flash_attn
        from flash_attn import flash_attn_func
        print("flash_attn:", flash_attn.__version__, flash_attn.__file__, flush=True)
        call = lambda q, k, v, c, sc: flash_attn_func(q, k, v, softmax_scale=sc, causal=c)

    torch.manual_seed(0)
    rows = []
    for D in (64, 128):
        H = 2048 // D
        for S in (512, 1024, 2048, 4096, 8192, 16384):
            if S > a.max_s:
                continue
            B = 16384 // S
            for c in (False, True):
                q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
                k = torch.randn_like(q); v = torch.randn_like(q)
                sc = 1.0 / math.sqrt(D)
                call(q, k, v, c, sc); torch.cuda.synchronize()
                t = bench(lambda: call(q, k, v, c, sc))
                fl = (2.0 if c else 4.0) * B * H * S * S * D
                tf = round(fl / t / 1e12, 2)
                rows.append({"impl": name, "D": D, "causal": int(c), "B": B, "S": S, "tf": tf})
                print(f"{name} D{D} c{int(c)} S{S}: {tf:.1f} TFLOPS", flush=True)
                del q, k, v; torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", a.out, len(rows), flush=True)

if __name__ == "__main__":
    main()
