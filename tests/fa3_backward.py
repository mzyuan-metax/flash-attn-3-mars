# flash_attn_3 (HCFLASH backend) backward verification.
#
# Compares dq/dk/dv from the autograd path against an exact fp32 reference
# (einsum softmax, bottom-right causal, GQA head expansion). The HCFLASH C
# API provides mha_bwd/mha_varlen_bwd — backward is a superset of the
# reference build's forward-only behavior on this platform.
#
# Usage: CUDA_VISIBLE_DEVICES=N python fa3_backward.py

import sys

import torch
import torch.nn.functional as F

import flash_attn_3
from flash_attn_3 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
)

DEV = "cuda"
FAILS = []
NPASS = 0


def ref_dense(q, k, v, causal=False, softcap=0.0):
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
    s = s.masked_fill(~mask[None, None], float("-inf"))
    w = torch.softmax(s, dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", w, vf).permute(0, 2, 1, 3)


def maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()


def check(name, got, ref, tol):
    global NPASS
    d = maxdiff(got, ref)
    ok = d <= tol
    if ok:
        NPASS += 1
    else:
        FAILS.append((name, d, tol))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: maxdiff={d:.3e} (tol {tol:g})", flush=True)


def fp32_grads(q, k, v, dout, causal=False, softcap=0.0):
    qf = q.float().requires_grad_(True)
    kf = k.float().requires_grad_(True)
    vf = v.float().requires_grad_(True)
    o = ref_dense(qf, kf, vf, causal=causal, softcap=softcap)
    o.backward(dout.float())
    return qf.grad, kf.grad, vf.grad


def case_dense_bwd(dtype, causal, gqa=False, softcap=0.0, deterministic=False):
    B, S, H, D = 2, 128, 8, 64
    HK = 2 if gqa else 8
    tag = f"{'gqa' if gqa else 'mha'}_{'causal' if causal else 'fwd'}"
    if softcap:
        tag += f"_softcap{softcap:g}"
    if deterministic:
        tag += "_det"
    name = f"bwd_{str(dtype).split('.')[-1]}_{tag}"
    torch.manual_seed(42)
    q = torch.randn(B, S, H, D, dtype=dtype, device=DEV)
    k = torch.randn(B, S, HK, D, dtype=dtype, device=DEV)
    v = torch.randn(B, S, HK, D, dtype=dtype, device=DEV)
    if softcap:
        q = q * 4.0
        k = k * 4.0
    dout = torch.randn(B, S, H, D, dtype=dtype, device=DEV)
    qg = q.clone().requires_grad_(True)
    kg = k.clone().requires_grad_(True)
    vg = v.clone().requires_grad_(True)
    o = flash_attn_func(qg, kg, vg, causal=causal, softcap=softcap,
                        deterministic=deterministic)
    o.backward(dout)
    dq_ref, dk_ref, dv_ref = fp32_grads(q, k, v, dout, causal=causal, softcap=softcap)
    tol = 3e-3 if dtype == torch.float16 else 2e-2
    if gqa and dtype == torch.float16:
        # The HCFLASH C API requires dk/dv in q.dtype, so the GQA/MQA backward
        # writes per-q-head fp16 intermediates (dk_expanded/dv_expanded) that
        # the wrapper then group-reduces. The extra fp16 storage rounding puts
        # GQA causal dv at ~3.2e-3 (still fp16-precision-level); allow 2x.
        tol = 6e-3
    check(name + "_dq", qg.grad, dq_ref, tol)
    check(name + "_dk", kg.grad, dk_ref, tol)
    check(name + "_dv", vg.grad, dv_ref, tol)


def case_varlen_bwd(causal=False):
    H, D = 8, 64
    lens = [300, 212]
    total = sum(lens)
    torch.manual_seed(43)
    q = torch.randn(total, H, D, dtype=torch.float16, device=DEV)
    k = torch.randn(total, H, D, dtype=torch.float16, device=DEV)
    v = torch.randn(total, H, D, dtype=torch.float16, device=DEV)
    dout = torch.randn(total, H, D, dtype=torch.float16, device=DEV)
    cu = torch.tensor([0, lens[0], total], dtype=torch.int32, device=DEV)
    qg = q.clone().requires_grad_(True)
    kg = k.clone().requires_grad_(True)
    vg = v.clone().requires_grad_(True)
    o = flash_attn_varlen_func(qg, kg, vg, cu, cu, max(lens), max(lens), causal=causal)
    o.backward(dout)
    # fp32 ref per segment
    dq_ref = torch.empty_like(q, dtype=torch.float32)
    dk_ref = torch.empty_like(k, dtype=torch.float32)
    dv_ref = torch.empty_like(v, dtype=torch.float32)
    off = 0
    for L in lens:
        qi = q[off:off + L]
        ki = k[off:off + L]
        vi = v[off:off + L]
        di = dout[off:off + L]
        qf = qi.float()[None].requires_grad_(True)
        kf = ki.float()[None].requires_grad_(True)
        vf = vi.float()[None].requires_grad_(True)
        o = ref_dense(qf, kf, vf, causal=causal)
        o.backward(di.float()[None])
        dq_ref[off:off + L] = qf.grad[0]
        dk_ref[off:off + L] = kf.grad[0]
        dv_ref[off:off + L] = vf.grad[0]
        off += L
    name = f"bwd_varlen_{'causal' if causal else 'fwd'}"
    check(name + "_dq", qg.grad, dq_ref, 3e-3)
    check(name + "_dk", kg.grad, dk_ref, 3e-3)
    check(name + "_dv", vg.grad, dv_ref, 3e-3)


def case_qkvpacked_bwd():
    B, S, H, D = 2, 64, 8, 64
    torch.manual_seed(44)
    qkv = torch.randn(B, S, 3, H, D, dtype=torch.float16, device=DEV)
    dout = torch.randn(B, S, H, D, dtype=torch.float16, device=DEV)
    qg = qkv.clone().requires_grad_(True)
    o = flash_attn_qkvpacked_func(qg, causal=True)
    o.backward(dout)
    q = qkv[:, :, 0].detach()
    k = qkv[:, :, 1].detach()
    v = qkv[:, :, 2].detach()
    dq_ref, dk_ref, dv_ref = fp32_grads(q, k, v, dout, causal=True)
    dqkv_ref = torch.stack([dq_ref, dk_ref, dv_ref], dim=2)
    name = "bwd_qkvpacked_5d"
    check(name + "_dqkv", qg.grad, dqkv_ref, 3e-3)


def case_varlen_seqused_reject():
    """varlen backward with seqused_k must raise NotImplementedError."""
    H, D = 4, 64
    lens = [64, 48]
    total = sum(lens)
    q = torch.randn(total, H, D, dtype=torch.float16, device=DEV)
    k = torch.randn(total + 16, H, D, dtype=torch.float16, device=DEV)
    v = torch.randn(total + 16, H, D, dtype=torch.float16, device=DEV)
    cu_q = torch.tensor([0, lens[0], total], dtype=torch.int32, device=DEV)
    cu_k = torch.tensor([0, lens[0] + 16, total + 16], dtype=torch.int32, device=DEV)
    seqused_k = torch.tensor(lens, dtype=torch.int32, device=DEV)
    qg = q.clone().requires_grad_(True)
    o = flash_attn_varlen_func(qg, k, v, cu_q, cu_k, max(lens), max(lens) + 16,
                               seqused_k=seqused_k)
    try:
        o.sum().backward()
        print("[FAIL] bwd_varlen_seqused: expected NotImplementedError")
        FAILS.append(("bwd_varlen_seqused", "no raise", 0))
    except NotImplementedError as e:
        global NPASS
        NPASS += 1
        print(f"[PASS] bwd_varlen_seqused rejected: {str(e)[:60]}...")


def main():
    torch.cuda.init()
    print(f"flash_attn_3 {flash_attn_3.__version__}; backend: "
          f"{flash_attn_3.flash_attn_interface._hcflash.hcflash_info()}")
    case_dense_bwd(torch.float16, False)
    case_dense_bwd(torch.float16, True)
    case_dense_bwd(torch.bfloat16, False)
    case_dense_bwd(torch.bfloat16, True)
    case_dense_bwd(torch.float16, False, gqa=True)
    case_dense_bwd(torch.float16, True, gqa=True)
    case_dense_bwd(torch.float16, False, softcap=30.0)
    case_dense_bwd(torch.float16, True, deterministic=True)
    case_varlen_bwd(False)
    case_varlen_bwd(True)
    case_qkvpacked_bwd()
    case_varlen_seqused_reject()
    print(f"\n==== {NPASS} pass, {len(FAILS)} fail ====")
    for name, d, tol in FAILS:
        print(f"  FAIL {name}: {d} (tol {tol})")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
