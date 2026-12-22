# flash_attn_3 (HPCC adaptation layer) end-to-end verification.
#
# Runs the verification matrix against an exact fp32 reference (manual
# einsum; bottom-right causal; GQA via head expansion) and prints a table.
#
# Usage:
#   python fa3_e2e.py                     # run matrix vs fp32 reference
#   python fa3_e2e.py --dump DIR          # run + save deterministic outputs for cross-compare
#   python fa3_e2e.py --compare DIR       # run + compare this env's outputs against dumped outputs
#
# Run once with the package under test and once with the reference build;
# --compare on the reference build yields direct output-vs-output diffs.

import argparse
import os
import sys
import zlib

import torch
import torch.nn.functional as F

import flash_attn_3
from flash_attn_3 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)

DEV = "cuda"


# ----------------------------- references ------------------------------

def ref_dense(q, k, v, causal=False, window=None, softcap=0.0):
    """Exact fp32 attention. q [B,Sq,H,D], k/v [B,Sk,HK,D] -> fp32 [B,Sq,H,D]."""
    B, Sq, H, D = q.shape
    Sk, HK = k.shape[1], k.shape[2]
    qf = q.permute(0, 2, 1, 3).float()
    kf = k.permute(0, 2, 1, 3).float()
    vf = v.permute(0, 2, 1, 3).float()
    rep = H // HK
    kf = kf.repeat_interleave(rep, dim=1)
    vf = vf.repeat_interleave(rep, dim=1)
    s = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * (D ** -0.5)
    if softcap > 0:
        s = torch.tanh(s / softcap) * softcap
    i = torch.arange(Sq, device=q.device)[:, None]
    j = torch.arange(Sk, device=q.device)[None, :]
    mask = torch.ones(Sq, Sk, dtype=torch.bool, device=q.device)
    if causal:
        mask = mask & (j <= (i + Sk - Sq))
    if window is not None:
        wl, wr = window
        lo = i + Sk - Sq - wl
        hi = i + Sk - Sq + wr
        mask = mask & (j >= lo) & (j <= hi)
    s = s.masked_fill(~mask[None, None], float("-inf"))
    w = torch.softmax(s, dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", w, vf).permute(0, 2, 1, 3)


def ref_varlen_segment(qq, kk, vv, causal=False):
    """Exact fp32 attention for one packed segment. [Lq,H,D],[Lk,HK,D] -> [Lq,H,D]."""
    return ref_dense(qq[None], kk[None], vv[None], causal=causal)[0]


# ------------------------------- helpers --------------------------------

def maxdiff_cos(a, b):
    a = a.float()
    b = b.float()
    d = (a - b).abs().max().item()
    c = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return d, c


RESULTS = {}


RESULTS_TENSORS = {}


def record(name, d, cos, extra=""):
    RESULTS[name] = (d, cos)
    flag = "PASS" if d < TOL.get(name, DEFAULT_TOL) else "FAIL"
    print(f"[{flag}] {name}: maxdiff={d:.3e} cos={cos:.6f} {extra}")


DEFAULT_TOL = 2e-2
TOL = {
    "dense_fp16": 3e-3,
    "dense_bf16": 1.5e-2,
    "varlen_fp16": 3e-3,
    "varlen_seqused_fp16": 3e-3,
    "qkvpacked_fp16": 3e-3,
    "softcap_fp16": 3e-3,
    "window_fp16": 3e-3,
    "kvcache_fp16": 3e-3,
    "kvcache_bf16": 1.5e-2,
    "kvcache_paged_fp16": 3e-3,
    "kvcache_batchidx_fp16": 3e-3,
    "kvcache_append_fp16": 3e-3,
    "kvcache_causal_fp16": 3e-3,
    "mqa_fp16": 3e-3,
    "lse_fp32": 5e-2,
}


def seeded(fn, seed):
    torch.manual_seed(seed)
    return fn()


# -------------------------------- cases ----------------------------------

def case_dense(dtype, D, causal, seed):
    B, S, H, HK = 2, 128, 8, 2

    def build():
        q = torch.randn(B, S, H, D, dtype=dtype, device=DEV)
        k = torch.randn(B, S, HK, D, dtype=dtype, device=DEV)
        v = torch.randn(B, S, HK, D, dtype=dtype, device=DEV)
        return q, k, v

    q, k, v = seeded(build, seed)
    o = flash_attn_func(q, k, v, causal=causal)
    ref = ref_dense(q, k, v, causal=causal)
    name = f"dense_{str(dtype).split('.')[-1]}_D{D}_{'causal' if causal else 'fwd'}"
    d, c = maxdiff_cos(o, ref)
    record(name, d, c, f"shape={tuple(o.shape)}")
    # lse check
    o2, lse = flash_attn_func(q, k, v, causal=causal, return_attn_probs=True)
    qf = q.permute(0, 2, 1, 3).float()
    kf = k.permute(0, 2, 1, 3).float().repeat_interleave(H // HK, dim=1)
    s = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * (D ** -0.5)
    if causal:
        i = torch.arange(S, device=DEV)[:, None]
        j = torch.arange(S, device=DEV)[None, :]
        s = s.masked_fill(~(j <= i)[None, None], float("-inf"))
    lse_ref = torch.logsumexp(s, dim=-1)
    dl, cl = maxdiff_cos(lse, lse_ref)
    record(f"lse_{name}", dl, cl, "lse [B,H,S]")
    return (q, k, v), o


def case_varlen(causal, seed, use_seqused=False):
    H, HK, D = 8, 2, 64
    lens = [300, 212]
    pad = 16 if use_seqused else 0

    def build():
        cu_q = torch.tensor([0, lens[0], lens[0] + lens[1]], dtype=torch.int32, device=DEV)
        cu_k = torch.tensor([0, lens[0] + pad, lens[0] + pad + lens[1]], dtype=torch.int32, device=DEV)
        total_q = cu_q[-1].item()
        total_k = cu_k[-1].item()
        qq = torch.randn(total_q, H, D, dtype=torch.float16, device=DEV)
        kk = torch.randn(total_k, HK, D, dtype=torch.float16, device=DEV)
        vv = torch.randn(total_k, HK, D, dtype=torch.float16, device=DEV)
        return qq, kk, vv, cu_q, cu_k

    qq, kk, vv, cu_q, cu_k = seeded(build, seed)
    kw = {}
    if use_seqused:
        kw["seqused_k"] = torch.tensor(lens, dtype=torch.int32, device=DEV)
    o = flash_attn_varlen_func(
        qq, kk, vv, cu_q, cu_k, max(lens), max(lens) + pad, causal=causal, **kw
    )
    refs = []
    for i, L in enumerate(lens):
        qi = qq[cu_q[i]:cu_q[i + 1]]
        ki = kk[cu_k[i]:cu_k[i] + L]
        vi = vv[cu_k[i]:cu_k[i] + L]
        refs.append(ref_varlen_segment(qi, ki, vi, causal=causal))
    ref = torch.cat(refs, dim=0)
    d, c = maxdiff_cos(o, ref)
    name = "varlen_fp16_causal_seqused" if use_seqused else f"varlen_fp16_{'causal' if causal else 'fwd'}"
    record(name, d, c, f"shape={tuple(o.shape)} lens={lens}")
    return o


def case_qkvpacked(seed):
    B, S, H, HK, D = 2, 64, 8, 2, 64

    def build5():
        return torch.randn(B, S, 3, H, D, dtype=torch.float16, device=DEV)

    def build4():
        return torch.randn(B, S, H + 2 * HK, D, dtype=torch.float16, device=DEV)

    qkv5 = seeded(build5, seed)
    o5 = flash_attn_qkvpacked_func(qkv5, causal=True)
    ref5 = ref_dense(qkv5[:, :, 0], qkv5[:, :, 1], qkv5[:, :, 2], causal=True)
    d, c = maxdiff_cos(o5, ref5)
    record("qkvpacked_5d_fp16_causal", d, c, f"shape={tuple(o5.shape)}")

    qkv4 = seeded(build4, seed + 1)
    o4 = flash_attn_qkvpacked_func(qkv4, causal=True, num_heads_q=H)
    ref4 = ref_dense(qkv4[..., :H, :], qkv4[..., H:H + HK, :], qkv4[..., H + HK:, :], causal=True)
    d, c = maxdiff_cos(o4, ref4)
    record("qkvpacked_4d_gqa_fp16_causal", d, c, f"shape={tuple(o4.shape)}")
    return o5, o4


def case_softcap_window(seed):
    B, S, H, HK, D = 2, 96, 8, 2, 64

    def build():
        q = torch.randn(B, S, H, D, dtype=torch.float16, device=DEV)
        k = torch.randn(B, S, HK, D, dtype=torch.float16, device=DEV)
        v = torch.randn(B, S, HK, D, dtype=torch.float16, device=DEV)
        return q, k, v

    q, k, v = seeded(build, seed)
    o = flash_attn_func(q, k, v, softcap=30.0)
    ref = ref_dense(q, k, v, softcap=30.0)
    d, c = maxdiff_cos(o, ref)
    record("softcap_fp16", d, c)

    o = flash_attn_func(q, k, v, window_size=(16, 0))
    ref = ref_dense(q, k, v, window=(16, 0))
    d, c = maxdiff_cos(o, ref)
    record("window_fp16", d, c, "causal-side window (16,0)")


def case_kvcache(dtype, seed, mode="plain"):
    B, H, HK, D = 2, 8, 2, 64
    Sc = 128

    def build():
        kc = torch.randn(B, Sc, HK, D, dtype=dtype, device=DEV)
        vc = torch.randn(B, Sc, HK, D, dtype=dtype, device=DEV)
        cs = torch.tensor([100, 64], dtype=torch.int32, device=DEV)
        qd = torch.randn(B, 1, H, D, dtype=dtype, device=DEV)
        return kc, vc, cs, qd

    kc, vc, cs, qd = seeded(build, seed)
    if mode == "plain":
        o = flash_attn_with_kvcache(qd, kc, vc, cache_seqlens=cs)
        refs = [ref_dense(qd[b:b + 1], kc[b:b + 1, :cs[b].item()], vc[b:b + 1, :cs[b].item()])[0]
                for b in range(B)]
        ref = torch.stack(refs)
        name = f"kvcache_{str(dtype).split('.')[-1]}_decode"
    elif mode == "paged":
        page_size = 256
        kc2 = torch.randn(4, page_size, HK, D, dtype=dtype, device=DEV)
        vc2 = torch.randn(4, page_size, HK, D, dtype=dtype, device=DEV)
        pt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=DEV)
        cs2 = torch.tensor([300, 400], dtype=torch.int32, device=DEV)
        o = flash_attn_with_kvcache(qd, kc2, vc2, cache_seqlens=cs2, page_table=pt)
        refs = []
        for b in range(B):
            L = cs2[b].item()
            npages = (L + page_size - 1) // page_size
            kseq = torch.cat([kc2[pt[b, j]] for j in range(npages)], dim=0)[:L][None]
            vseq = torch.cat([vc2[pt[b, j]] for j in range(npages)], dim=0)[:L][None]
            refs.append(ref_dense(qd[b:b + 1], kseq, vseq)[0])
        ref = torch.stack(refs)
        name = "kvcache_paged_fp16"
    elif mode == "batchidx":
        kc3 = torch.randn(3, Sc, HK, D, dtype=dtype, device=DEV)
        vc3 = torch.randn(3, Sc, HK, D, dtype=dtype, device=DEV)
        cbi = torch.tensor([2, 0], dtype=torch.int32, device=DEV)
        o = flash_attn_with_kvcache(qd, kc3, vc3, cache_seqlens=cs, cache_batch_idx=cbi)
        refs = []
        for b in range(B):
            cb = cbi[b].item()
            refs.append(ref_dense(qd[b:b + 1], kc3[cb:cb + 1, :cs[b].item()],
                                  vc3[cb:cb + 1, :cs[b].item()])[0])
        ref = torch.stack(refs)
        name = "kvcache_batchidx_fp16"
    elif mode == "causal":
        qd2 = torch.randn(B, 4, H, D, dtype=dtype, device=DEV)
        o = flash_attn_with_kvcache(qd2, kc, vc, cache_seqlens=cs, causal=True)
        refs = [ref_dense(qd2[b:b + 1], kc[b:b + 1, :cs[b].item()], vc[b:b + 1, :cs[b].item()],
                         causal=True)[0] for b in range(B)]
        ref = torch.stack(refs)
        name = "kvcache_causal_fp16"
    elif mode == "append":
        # k/v supplied: FA2 backend updates cache inplace and attends to updated cache.
        # (Reference build ignores k/v here — expected deviation, documented.)
        kc4, vc4 = kc.clone(), vc.clone()
        kd = torch.randn(B, 1, HK, D, dtype=dtype, device=DEV)
        vd = torch.randn(B, 1, HK, D, dtype=dtype, device=DEV)
        o = flash_attn_with_kvcache(qd, kc4, vc4, k=kd, v=vd, cache_seqlens=cs)
        refs = []
        for b in range(B):
            L = cs[b].item() + 1
            kmat = torch.cat([kc[b:b + 1, :L - 1], kd[b:b + 1]], dim=1)
            vmat = torch.cat([vc[b:b + 1, :L - 1], vd[b:b + 1]], dim=1)
            refs.append(ref_dense(qd[b:b + 1], kmat, vmat)[0])
        ref = torch.stack(refs)
        inplace = max((kc4[b, cs[b].item()].float() - kd[b, 0].float()).abs().max().item()
                      for b in range(B))
        name = "kvcache_append_fp16"
        extra = f"inplace_diff={inplace:.1e}"
    else:
        raise ValueError(mode)
    d, c = maxdiff_cos(o, ref)
    record(name, d, c, extra if mode == "append" else f"shape={tuple(o.shape)}")
    return o


def case_mqa(seed):
    B, S, H, D = 2, 64, 8, 64

    def build():
        q = torch.randn(B, S, H, D, dtype=torch.float16, device=DEV)
        k = torch.randn(B, S, 1, D, dtype=torch.float16, device=DEV)
        v = torch.randn(B, S, 1, D, dtype=torch.float16, device=DEV)
        return q, k, v

    q, k, v = seeded(build, seed)
    o = flash_attn_func(q, k, v, causal=True)
    ref = ref_dense(q, k, v, causal=True)
    d, c = maxdiff_cos(o, ref)
    record("mqa_fp16_causal", d, c)
    return o


def case_kvcache_lse(seed):
    B, H, HK, D, Sc = 2, 8, 2, 64, 64
    kc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    vc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    cs = torch.tensor([40, 64], dtype=torch.int32, device=DEV)
    qd = torch.randn(B, 1, H, D, dtype=torch.float16, device=DEV)
    r = flash_attn_with_kvcache(qd, kc, vc, cache_seqlens=cs, return_softmax_lse=True)
    assert len(r) == 4, f"expected 4-tuple, got {len(r)}"
    out, lse, out_acc, lse_acc = r
    assert out.shape == (B, 1, H, D) and lse.shape == (B, H, 1)
    # num_splits == 1 -> empty accumulators; num_splits > 1 (heuristic) ->
    # real fp32 partial sums [ns, B, H, Sq] / [ns, B, H, Sq, d_rounded]
    if out_acc.numel() == 0:
        assert lse_acc.numel() == 0
    else:
        ns = out_acc.shape[0]
        assert ns == lse_acc.shape[0] and ns > 1
        assert out_acc.shape == (ns, B, H, 1, out_acc.shape[-1])
        assert lse_acc.shape == (ns, B, H, 1)
        assert out_acc.dtype == torch.float32 and lse_acc.dtype == torch.float32
        print(f"[INFO] kvcache split-KV accumulators: num_splits={ns}")
    # lse vs fp32 reference
    refs = []
    for b in range(B):
        L = cs[b].item()
        qf = qd[b:b + 1].permute(0, 2, 1, 3).float()
        kf = kc[b:b + 1, :L].permute(0, 2, 1, 3).float().repeat_interleave(H // HK, dim=1)
        s = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * (D ** -0.5)
        refs.append(torch.logsumexp(s, dim=-1))
    lse_ref = torch.cat(refs)
    d, c = maxdiff_cos(lse, lse_ref)
    record("kvcache_lse_fp32", d, c, "4-tuple contract ok")


# ------------------------------ dump/compare -----------------------------

def dump_enabled():
    return os.environ.get("FA3_DUMP_DIR")


def compare_enabled():
    return os.environ.get("FA3_COMPARE_DIR")


DUMPS = {}


def maybe_dump(name, *tensors):
    RESULTS_TENSORS[name] = tensors[0].detach().float().cpu()
    d = dump_enabled()
    if d:
        DUMPS[name] = tuple(t.detach().float().cpu() for t in tensors)


def run_compare(dirpath):
    print(f"== cross-compare against dumps in {dirpath} ==")
    ours = torch.load(os.path.join(dirpath, "fa3_dump.pt"), map_location="cpu")
    worst = 0.0
    for name, tensors in ours.items():
        if name not in RESULTS_TENSORS:
            print(f"[SKIP] {name}: not produced by this run")
            continue
        mine = RESULTS_TENSORS[name]
        d = (mine - tensors[0]).abs().max().item()
        worst = max(worst, d)
        print(f"[XDIFF] {name}: this_env_vs_dumped maxdiff={d:.3e}")
    print(f"== worst this_env_vs_dumped = {worst:.3e} ==")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=None)
    ap.add_argument("--compare", default=None)
    args = ap.parse_args()
    if args.dump:
        os.environ["FA3_DUMP_DIR"] = args.dump
    if args.compare:
        os.environ["FA3_COMPARE_DIR"] = args.compare

    print(f"flash_attn_3 version: {flash_attn_3.__version__}")
    print(f"device: {torch.cuda.get_device_name(0)}")

    # dense matrix (blueprint 2): fp16/bf16 x D64/D128 x fwd/causal
    for dtype in (torch.float16, torch.bfloat16):
        for D in (64, 128):
            for causal in (False, True):
                key = f"dense_{str(dtype).split('.')[-1]}_D{D}_{'causal' if causal else 'fwd'}"
                (q, k, v), o = case_dense(dtype, D, causal, seed=zlib.crc32(key.encode()) % (2**31))
                maybe_dump(key, o)

    # MQA
    o = case_mqa(1234)
    maybe_dump("mqa_fp16_causal", o)

    # varlen (blueprint 2): lens=[300,212] H8 D64
    for causal in (False, True):
        key = f"varlen_fp16_{'causal' if causal else 'fwd'}"
        o = case_varlen(causal, seed=2345)
        maybe_dump(key, o)
    o = case_varlen(True, seed=2346, use_seqused=True)
    maybe_dump("varlen_fp16_causal_seqused", o)

    # qkvpacked
    o5, o4 = case_qkvpacked(3456)
    maybe_dump("qkvpacked_5d_fp16_causal", o5)
    maybe_dump("qkvpacked_4d_gqa_fp16_causal", o4)

    # softcap / window
    o = case_softcap_window(4567)

    # kvcache family
    for mode, dtype, seed in [
        ("plain", torch.float16, 5678),
        ("plain", torch.bfloat16, 5679),
        ("paged", torch.float16, 5680),
        ("batchidx", torch.float16, 5681),
        ("causal", torch.float16, 5682),
        ("append", torch.float16, 5683),
    ]:
        o = case_kvcache(dtype, seed, mode)
        maybe_dump(f"kvcache_{mode}_{str(dtype).split('.')[-1]}", o)

    case_kvcache_lse(6789)

    # rotary sanity (runs; exact check via cross-compare)
    torch.manual_seed(7777)
    B, H, HK, D, Sc = 1, 4, 2, 64, 32
    kc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    vc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    qd = torch.randn(B, 1, H, D, dtype=torch.float16, device=DEV)
    kd = torch.randn(B, 1, HK, D, dtype=torch.float16, device=DEV)
    vd = torch.randn(B, 1, HK, D, dtype=torch.float16, device=DEV)
    rc = torch.randn(64, D // 2, dtype=torch.float16, device=DEV)
    rs = torch.randn(64, D // 2, dtype=torch.float16, device=DEV)
    o_rot = flash_attn_with_kvcache(qd, kc, vc, k=kd, v=vd, cache_seqlens=8,
                                    rotary_cos=rc, rotary_sin=rs)
    maybe_dump("kvcache_rotary_fp16", o_rot)
    print(f"[INFO] kvcache_rotary ran, shape={tuple(o_rot.shape)}")

    # rotary with appended k/v (causal single-token decode; exact fp32 ref).
    # NOTE: FA2 requires k/v when rotary is given (same rule + same error
    # message as the reference build). Reference: rotate q_0 and k_new at
    # position cache_seqlens (interleaved pairs), update cache, attend.
    torch.manual_seed(8888)
    B, H, HK, D, Sc = 2, 8, 2, 64, 48
    kc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    vc = torch.randn(B, Sc, HK, D, dtype=torch.float16, device=DEV)
    qd = torch.randn(B, 1, H, D, dtype=torch.float16, device=DEV)
    kd = torch.randn(B, 1, HK, D, dtype=torch.float16, device=DEV)
    vd = torch.randn(B, 1, HK, D, dtype=torch.float16, device=DEV)
    cs = torch.tensor([20, 30], dtype=torch.int32, device=DEV)
    rc = torch.randn(128, D // 2, dtype=torch.float16, device=DEV)
    rs = torch.randn(128, D // 2, dtype=torch.float16, device=DEV)
    o_rotq = flash_attn_with_kvcache(qd, kc, vc, k=kd, v=vd, cache_seqlens=cs, causal=True,
                                     rotary_cos=rc, rotary_sin=rs)

    def rot_pairs(x, cos, sin):
        # x [..., D] -> interleaved-pair rotation with cos/sin [..., D//2]
        shape = x.shape
        x = x.view(*shape[:-1], D // 2, 2)
        x0, x1 = x[..., 0].clone(), x[..., 1].clone()
        out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
        return out.view(*shape)

    refs = []
    for b in range(B):
        base = cs[b].item()
        cos = rc[base].float()
        sin = rs[base].float()
        q0 = rot_pairs(qd[b, 0].float(), cos, sin)                 # [H, D]
        krot = rot_pairs(kd[b, 0].float(), cos, sin)               # [HK, D]
        kfull = torch.cat([kc[b, :base].float(), krot[None]], dim=0)   # [L, HK, D]
        vfull = torch.cat([vc[b, :base].float(), vd[b, 0].float()[None]], dim=0)
        qi = q0[None, :, None, :]                                  # [1, H, 1, D]
        ki = kfull[None].permute(0, 2, 1, 3).repeat_interleave(H // HK, dim=1)  # [1, H, L, D]
        vi = vfull[None].permute(0, 2, 1, 3).repeat_interleave(H // HK, dim=1)
        s = torch.einsum("bhqd,bhkd->bhqk", qi, ki) * (D ** -0.5)
        refs.append(torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s, dim=-1), vi)[0, :, 0, :])
    ref = torch.stack(refs)                                        # [B, H, D]
    d, c = maxdiff_cos(o_rotq[:, 0], ref)
    record("kvcache_rotary_append_causal_fp16", d, c, f"shape={tuple(o_rotq.shape)}")
    maybe_dump("kvcache_rotary_append_causal_fp16", o_rotq)

    # structure checks
    o, lse = flash_attn_func(
        torch.randn(1, 16, 4, 64, dtype=torch.float16, device=DEV),
        torch.randn(1, 16, 4, 64, dtype=torch.float16, device=DEV),
        torch.randn(1, 16, 4, 64, dtype=torch.float16, device=DEV),
        return_attn_probs=True)
    assert o.shape == (1, 16, 4, 64) and lse.shape == (1, 4, 16)
    print("[PASS] return_attn_probs dense contract (out, lse[B,H,S])")

    # fp8 gate
    try:
        q8 = torch.randn(1, 8, 4, 64, device=DEV).to(torch.float8_e4m3fn)
        flash_attn_func(q8, q8, q8)
        print("[FAIL] fp8 gate did not raise")
    except RuntimeError as e:
        print(f"[PASS] fp8 gate raised: {e}")

    # fp16 + descale ignored (reference parity)
    q = torch.randn(1, 16, 4, 64, dtype=torch.float16, device=DEV)
    o_a = flash_attn_func(q, q, q)
    o_b = flash_attn_func(q, q, q, q_descale=torch.tensor([1.0], device=DEV),
                          k_descale=torch.tensor([1.0], device=DEV),
                          v_descale=torch.tensor([1.0], device=DEV))
    print(f"[{'PASS' if (o_a - o_b).abs().max().item() == 0 else 'FAIL'}] fp16+descale ignored (diff=0)")

    # attention_chunk is a scheduling no-op (reference parity)
    torch.manual_seed(999)
    q = torch.randn(1, 32, 4, 64, dtype=torch.float16, device=DEV)
    k = torch.randn(1, 32, 2, 64, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 32, 2, 64, dtype=torch.float16, device=DEV)
    o0 = flash_attn_func(q, k, v)
    o1 = flash_attn_func(q, k, v, attention_chunk=16)
    o2 = flash_attn_func(q, k, v, num_splits=4, pack_gqa=True, sm_margin=8)
    d = max((o0 - o1).abs().max().item(), (o0 - o2).abs().max().item())
    print(f"[{'PASS' if d == 0 else 'FAIL'}] attention_chunk/num_splits/pack_gqa/sm_margin no-op (diff={d:.1e})")

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        torch.save(DUMPS, os.path.join(args.dump, "fa3_dump.pt"))
        print(f"dumped {len(DUMPS)} tensors to {args.dump}/fa3_dump.pt")
    if args.compare:
        run_compare(args.compare)

    # summary
    fails = [n for n, (d, _) in RESULTS.items() if d >= TOL.get(n, DEFAULT_TOL)]
    print(f"\n== SUMMARY: {len(RESULTS)} checks, {len(fails)} FAIL ==")
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
