"""Cross-implementation forward attention benchmark, Mars HTHPCC. fp16 only.

Usage: python cross_impl_bench.py <impl> [--smoke]
  impl in: native | triton | tilelang | fa2 | fa3
  (fa2 vs fa2-2.8.3 is decided by the environment: which flash_attn the
   interpreter picks up -- run with/without PYTHONPATH pointing at the
   FA2 2.8.3 source tree)

Grid (upstream-like): d in (64, 128), heads = 2048 // d, causal on/off,
  (b, s) in [(32,512),(16,1024),(8,2048),(4,4096),(2,8192),(1,16384)]
  (batch = 16384 / seqlen, hidden = 2048)

Methodology (identical for every impl):
  warmup 2 iters + torch.cuda.synchronize() + time.perf_counter loop,
  12 iters (6 for s >= 8192); TFLOPS = 4*b*s^2*heads*d / t, causal halved.
  Host-side per-call overhead of JIT-based impls (triton/tilelang) is
  included, same as any wall-clock benchmark.

Correctness: max|diff| vs fp32 SDPA reference, head-chunked to bound memory.
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

DT = torch.float16
SHAPES = [(32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)]
DIMS = [64, 128]


def bench(fn, iters, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def ref_fp32(q, k, v, causal):
    """fp32 SDPA reference, per-head chunked (bounds s^2 fp32 memory)."""
    b, s, h, d = q.shape
    out = torch.empty(b, s, h, d, device=q.device, dtype=torch.float32)
    for hh in range(h):
        # (b, s, d) per head -> 4D (b, 1, s, d) for SDPA (N, H, L, E)
        qi = q[:, :, hh].float().unsqueeze(1)
        ki = k[:, :, hh].float().unsqueeze(1)
        vi = v[:, :, hh].float().unsqueeze(1)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal).squeeze(1)
        out[:, :, hh] = oi
    return out


# --------------------------------------------------------------------------
# triton (hcTriton) implementation.
# Same algorithm + shape-aware tuned block config as the maintainer's
# hcTriton flash-attention example (config from a sweep on
# Mars: s <= 2048 -> BM=64/BN=16/4 warps; s >= 4096 -> BM=128/BN=32/8 warps),
# extended here with fp16 dtype (via pointer element type) and causal
# masking (diagonal-block mask + loop bound to the diagonal block).
# Lazily built so impls without triton (e.g. tileops-venv) can import this
# module for other backends.
# --------------------------------------------------------------------------
def _make_triton_fn():
    import triton
    import triton.language as tl

    @triton.jit
    def _attn_fwd_kernel(Q, K, V, O, sm_scale,
                         N_CTX: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, IS_CAUSAL: tl.constexpr):
        pid_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        b = off_hz // H
        h = off_hz % H
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + ((b * N_CTX + offs_m[:, None]) * H + h) * D + offs_d[None, :])
        m_i = tl.full([BM], float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)
        if IS_CAUSAL:
            hi = tl.minimum((pid_m + 1) * BM, N_CTX)
        else:
            hi = N_CTX
        for start_n in range(0, hi, BN):
            offs_n = start_n + tl.arange(0, BN)
            k = tl.load(K + ((b * N_CTX + offs_n[:, None]) * H + h) * D + offs_d[None, :])
            v = tl.load(V + ((b * N_CTX + offs_n[:, None]) * H + h) * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if IS_CAUSAL:
                qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_new = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
            m_i = m_new
            l_i = l_new
        acc = acc / l_i[:, None]
        tl.store(O + ((b * N_CTX + offs_m[:, None]) * H + h) * D + offs_d[None, :],
                 acc.to(O.dtype.element_ty))

    def triton_flash_attn_func(q, k, v, causal=False):
        b, s, h, d = q.shape
        if s >= 4096:
            block_m, block_n, num_warps = 128, 32, 8
        else:
            block_m, block_n, num_warps = 64, 16, 4
        o = torch.empty_like(q)
        grid = (s // block_m, b * h)
        sm_scale = 1.0 / math.sqrt(d)
        _attn_fwd_kernel[grid](q, k, v, o, sm_scale, N_CTX=s, H=h, D=d,
                               BM=block_m, BN=block_n, IS_CAUSAL=causal,
                               num_warps=num_warps)
        return o

    return triton_flash_attn_func


# --------------------------------------------------------------------------
# implementation registry
# --------------------------------------------------------------------------
def make_impl(name):
    if name == "native":
        def fn(q, k, v, causal):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=causal).transpose(1, 2)
        return fn, "torch SDPA (native)"

    if name == "triton":
        return _make_triton_fn(), "hcTriton flash-attention fwd (tuned shape-aware config)"

    if name == "tilelang":
        _tl_src = os.environ.get("TILELANG_SRC", "")
        if _tl_src:
            sys.path.insert(0, _tl_src)
        from example_mha_fwd_bshd import flashattn
        cache = {}

        def fn(q, k, v, causal):
            b, s, h, d = q.shape
            key = (b, s, h, d, causal)
            kern = cache.get(key)
            if kern is None:
                kern = flashattn(b, h, s, d, causal,
                                 block_M=64, block_N=32, num_stages=1, threads=128)
                cache[key] = kern
            return kern(q, k, v)
        return fn, "TileLang flash-attention fwd (example_mha_fwd_bshd, BM=64/BN=32/128thr)"

    if name in ("fa2", "fa3"):
        if name == "fa2":
            import flash_attn
            from flash_attn import flash_attn_func
            label = f"flash_attn {flash_attn.__version__} @ {flash_attn.__file__}"
        else:
            import flash_attn_3
            from flash_attn_3 import flash_attn_func
            label = f"flash_attn_3 @ {flash_attn_3.__file__}"

        def fn(q, k, v, causal):
            return flash_attn_func(q, k, v, causal=causal)
        return fn, label

    raise SystemExit(f"unknown impl {name}")


def main():
    name = sys.argv[1]
    smoke = "--smoke" in sys.argv
    fn, label = make_impl(name)
    shapes = [(8, 2048)] if smoke else SHAPES
    torch.manual_seed(0)
    print(f"=== impl={name} : {label} ===", flush=True)
    print(f"torch {torch.__version__} device {torch.cuda.get_device_name(0)}", flush=True)
    for d in DIMS:
        heads = 2048 // d
        for causal in (False, True):
            for b, s in shapes:
                tag = f"d={d} causal={int(causal)} b={b} s={s}"
                try:
                    q = torch.randn(b, s, heads, d, device="cuda", dtype=DT)
                    k = torch.randn(b, s, heads, d, device="cuda", dtype=DT)
                    v = torch.randn(b, s, heads, d, device="cuda", dtype=DT)
                    out = fn(q, k, v, causal)
                    torch.cuda.synchronize()
                    if out.shape != q.shape or out.dtype != DT:
                        print(f"FAIL {tag}: bad out shape/dtype {tuple(out.shape)} {out.dtype}", flush=True)
                        continue
                    ref = ref_fp32(q, k, v, causal)
                    md = (out.float() - ref).abs().max().item()
                    it = 6 if s >= 8192 else 12
                    ms = bench(lambda: fn(q, k, v, causal), it)
                    fl = 4 * b * s * s * heads * d // (2 if causal else 1)
                    print(f"OK {tag} ms={ms:.3f} TFLOPS={fl / ms / 1e9:.1f} maxdiff={md:.4e}", flush=True)
                    del q, k, v, out, ref
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"FAIL {tag} {type(e).__name__}: {str(e)[:200]}", flush=True)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
