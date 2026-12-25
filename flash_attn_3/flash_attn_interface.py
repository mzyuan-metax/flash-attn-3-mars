# Copyright (c) 2023, Tri Dao.
# FlashAttention-3 public API — HPCC (Mars) implementation.
#
# This module provides the flash_attn_3 public API surface (function
# signatures, keyword names, return contracts, and error behavior) backed by
# REAL native flash-attention kernels: the Mars HTHPCC SDK's HCFLASH library
# (`libhcFlashAttn.so`, HCFLASH 2.0.0, native htcore1000/htcore1500 kernels),
# reached through the ctypes binding in `flash_attn_3._hcflash`.
#
# Backend routing (`_hcflash` -> libhcFlashAttn.so C API):
#   * dense attention          -> mha_fwd
#   * qkv-packed attention     -> mha_fwd (after unbind/split)
#   * varlen attention         -> mha_varlen_fwd (incl. seqused_k)
#   * kvcache / paged / rotary -> mha_fwd_kvcache (incl. k/v append, split-KV
#                                 with fp32 accumulators)
#   * backward (dense/varlen)  -> mha_bwd / mha_varlen_bwd
#
# Semantics (verified on Mars GPU / htcore1000):
#   * tensor layout [B, S, H, D] (NOT [B, H, S, D]); MQA/GQA supported
#   * causal mask aligned to the bottom-right corner of the attention matrix
#   * softmax_scale default: (headdim_q + headdim_qv) ** -0.5
#   * return_attn_probs=True -> (out, softmax_lse); softmax_lse is [B, H, S]
#     for dense and [H, total_q] for varlen
#   * with_kvcache return_softmax_lse=True -> (out, softmax_lse, out_accum,
#     softmax_lse_accum) 4-tuple; with num_splits > 1 the accumulators hold
#     the real per-split partial sums (fp32)
#   * kvcache k/v append: k/v are written into the cache in place at
#     cache_seqlens and attended over (documented semantics; the reference
#     build on this platform ignores k/v — see AGENTS.md)
#   * softcap: tanh-cap semantics tanh(qk*scale/softcap)*softcap (the HCFLASH
#     kernel path implements this correctly; the reference wheel's softcap
#     output is broken on this platform)
#   * fp8 inputs (float8_e4m3fn / float8_e5m2) raise
#     RuntimeError("only htcore1600 series support fp8 attention") — the
#     HCFLASH kernel path supports fp16/bf16 only; descale tensors passed
#     together with fp16/bf16 inputs are accepted and ignored
#   * qv is accepted for signature compatibility; head_size_v != 512 raises
#     RuntimeError("q_v is only supported for head_size_v == 512");
#     head_size_v == 512 raises NotImplementedError (no qv kernel in HCFLASH)
#   * backward is SUPPORTED (mha_bwd/mha_varlen_bwd) — a superset of the
#     reference build's forward-only behavior on this platform; varlen
#     backward with seqused_k raises NotImplementedError (no C API support)
#   * flash_attn_combine and get_scheduler_metadata raise NotImplementedError
#     (not present in the HCFLASH C API)
#   * attention_chunk / pack_gqa / sm_margin / scheduler_metadata /
#     num_splits (dense/varlen) are FA3 scheduling surface: accepted for
#     signature compatibility and ignored (they do not change the
#     mathematical result); with_kvcache num_splits is honored (1..128, 0 =
#     heuristic via the library's compute_num_splits)

from typing import Optional, Union, Tuple

import torch
import torch.nn as nn

from . import _hcflash

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def round_multiple(x, m):
    return (x + m - 1) // m * m


def round_up_headdim(head_size: int) -> int:
    if head_size <= 64:
        return 64
    if head_size <= 96:
        return 96
    if head_size <= 128:
        return 128
    if head_size <= 192:
        return 192
    if head_size <= 256:
        return 256
    return 256


def _check_fp8_gate(*tensors):
    """fp8 attention requires the htcore1600 series; the HCFLASH kernel path
    supports fp16/bf16 only. Mirror the reference stack's error on
    unsupported builds."""
    for t in tensors:
        if t is not None and t.dtype in _FP8_DTYPES:
            raise RuntimeError("only htcore1600 series support fp8 attention")


def _check_qv(qv):
    if qv is None:
        return
    if qv.shape[-1] != 512:
        raise RuntimeError("q_v is only supported for head_size_v == 512")
    raise NotImplementedError(
        "qv (head_size_v == 512) is not supported by the HCFLASH backend; "
        "the flash-attention kernels do not implement a separate value-query projection."
    )


def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_new: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    kv_batch_idx: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    seqlens_rotary: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_fp8_gate(q, k, v)
    _check_qv(qv)
    if out_ is not None:
        raise NotImplementedError(
            "preallocated out_ is not supported by the HCFLASH backend."
        )
    if seqused_q is not None:
        raise NotImplementedError(
            "seqused_q is not supported by the HCFLASH backend; pack q with "
            "exact lengths via cu_seqlens_q instead."
        )
    if cu_seqlens_k_new is not None or seqlens_rotary is not None:
        raise NotImplementedError(
            "the varlen-decode surface (cu_seqlens_k_new / seqlens_rotary) is "
            "not supported by the HCFLASH backend."
        )
    if leftpad_k is not None:
        raise NotImplementedError(
            "leftpad_k (cache_leftpad) is not supported by the HCFLASH "
            "backend: the C API never reads the extend-parameter leftpad "
            "into the kernel params, so it would be silently ignored."
        )

    q, k, k_new, v_new = [maybe_contiguous(x) for x in (q, k, k_new, v_new)]
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new = [
        maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new)
    ]
    seqused_q, seqused_k = [maybe_contiguous(x) for x in (seqused_q, seqused_k)]
    page_table, kv_batch_idx = [maybe_contiguous(x) for x in (page_table, kv_batch_idx)]
    rotary_cos, rotary_sin = [maybe_contiguous(x) for x in (rotary_cos, rotary_sin)]

    window_size = (window_size_left, window_size_right)

    is_kvcache = (
        k_new is not None or v_new is not None or page_table is not None
        or kv_batch_idx is not None or leftpad_k is not None
        or rotary_cos is not None or rotary_sin is not None
        or (cu_seqlens_q is None and seqused_k is not None)
    )

    if cu_seqlens_q is not None:
        # ------------------------- varlen path -------------------------
        out, softmax_lse = _hcflash.hc_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )
    elif is_kvcache:
        # ------------------------- kvcache path ------------------------
        out, softmax_lse, out_accum, softmax_lse_accum = _hcflash.hc_fwd_kvcache(
            q,
            k,
            v,
            k_new,
            v_new,
            seqused_k,  # cache_seqlens
            rotary_cos,
            rotary_sin,
            kv_batch_idx,  # cache_batch_idx
            page_table,  # block_table
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            rotary_interleaved=rotary_interleaved,
            num_splits=num_splits,
        )
        return out, softmax_lse, out_accum, softmax_lse_accum
    else:
        # ------------------------- dense path --------------------------
        out, softmax_lse = _hcflash.hc_fwd(
            q,
            k,
            v,
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )

    if out is None:
        raise RuntimeError("flash_attn_3 (HCFLASH backend) produced no output")

    out_accum = torch.tensor([], device=out.device)
    softmax_lse_accum = torch.tensor([], device=out.device)

    return out, softmax_lse, out_accum, softmax_lse_accum


def _flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward via the HCFLASH C API (mha_bwd / mha_varlen_bwd).

    Returns (dq, dk, dv) with the original (unpadded) head dimension.
    """
    if seqused_q is not None:
        raise NotImplementedError(
            "seqused_q is not supported by the HCFLASH backend."
        )
    if cu_seqlens_q is not None:
        if seqused_k is not None:
            raise NotImplementedError(
                "varlen backward with seqused_k is not supported by the "
                "HCFLASH backend (mha_varlen_bwd has no seqused_k parameter)."
            )
        return _hcflash.hc_varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal=is_causal,
            window_size=(window_size_left, window_size_right),
            softcap=softcap,
            deterministic=deterministic,
        )
    return _hcflash.hc_bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        softmax_scale,
        causal=is_causal,
        window_size=(window_size_left, window_size_right),
        softcap=softcap,
        deterministic=deterministic,
    )


def setup_context(ctx, inputs, output):
    q, k, v = inputs[:3]
    out, softmax_lse, _, _ = output
    ctx.save_for_backward(q, k, v, out, softmax_lse)
    ctx.softmax_scale = inputs[-11]
    ctx.causal = inputs[-10]
    ctx.window_size = [inputs[-9], inputs[-8]]
    ctx.attention_chunk = inputs[-7]
    ctx.softcap = inputs[-6]
    ctx.sm_margin = inputs[-1]


def _backward(ctx, dout, *grads):
    q, k, v, out, softmax_lse = ctx.saved_tensors
    dq, dk, dv = _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        None, None,  # cu_seqlens_q, cu_seqlens_k,
        None, None,  # seqused_q, seqused_k,
        None, None,  # max_seqlen_q, max_seqlen_k,
        ctx.softmax_scale,
        ctx.causal,
        ctx.window_size[0],
        ctx.window_size[1],
        ctx.softcap,
        False,  # deterministic
        ctx.sm_margin,
    )
    return dq, dk, dv, *((None,) * 21)


class _FlashAttnFuncMixin:

    _supports_fwd_only = False  # HCFLASH backend provides backward

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv=None,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
        out, softmax_lse, out_accum, softmax_lse_accum = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            qv,
            None,  # out
            None, None, None,  # cu_seqlens_q/k/k_new
            None, None,  # seqused_q/k
            None, None,  # max_seqlen_q/k
            None, None, None,  # page_table, kv_batch_idx, leftpad_k
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        dq, dk, dv = _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None,  # cu_seqlens_q, cu_seqlens_k,
            None, None,  # seqused_q, seqused_k,
            None, None,  # max_seqlen_q, max_seqlen_k,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnQKVPackedFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        qkv,
        softmax_scale,
        causal,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        deterministic=False,
        num_heads_q=None,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        _check_fp8_gate(qkv)
        if qkv.dim() == 5:
            assert qkv.shape[-3] == 3
            q, k, v = qkv.unbind(dim=-3)
        else:
            assert qkv.dim() == 4
            assert num_heads_q is not None
            num_heads_k = (qkv.shape[2] - num_heads_q) // 2
            assert num_heads_k * 2 + num_heads_q == qkv.shape[2]
            q, k, v = qkv.split([num_heads_q, num_heads_k, num_heads_k], dim=-2)
        out, softmax_lse, out_accum, softmax_lse_accum = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            None,  # qv
            None,  # out
            None, None, None,  # cu_seqlens_q/k/k_new
            None, None,  # seqused_q/k
            None, None,  # max_seqlen_q/k
            None, None, None,  # page_table, kv_batch_idx, leftpad_k
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            sm_margin=sm_margin,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.ndim = qkv.dim()
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        dq, dk, dv = _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None,  # cu_seqlens_q, cu_seqlens_k,
            None, None,  # seqused_q, seqused_k,
            None, None,  # max_seqlen_q, max_seqlen_k,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        if ctx.ndim == 5:
            qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
            dqkv = torch.empty(qkv_shape, dtype=dq.dtype, device=dq.device)
            dqkv.unbind(dim=-3)[0].copy_(dq)
            dqkv.unbind(dim=-3)[1].copy_(dk)
            dqkv.unbind(dim=-3)[2].copy_(dv)
        else:
            num_heads_q = q.shape[2]
            num_heads_k = k.shape[2]
            qkv_shape = q.shape[:-2] + (num_heads_q + num_heads_k * 2, *q.shape[-2:])
            dqkv = torch.cat([dq, dk, dv], dim=-2)
        dqkv = dqkv[..., : dout.shape[-1]]
        return dqkv, None, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnFunc(_FlashAttnFuncMixin, torch.autograd.Function):

    pass


class FlashAttnVarlenFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv=None,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
        out, softmax_lse, out_accum, softmax_lse_accum = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            qv,
            None,  # out
            cu_seqlens_q,
            cu_seqlens_k,
            None,  # cu_seqlens_k_new
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            None, None, None,  # page_table, kv_batch_idx, leftpad_k
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        dq, dk, dv = _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def flash_attn_qkvpacked_func(
    qkv,
    softmax_scale=None,
    causal=False,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    deterministic=False,
    num_heads_q=None,
    sm_margin=0,
    return_attn_probs=False,
):
    """
    dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    flash_attn_kvpacked_func and flash_attn_func.

    Arguments:
        qkv: (batch_size, seqlen, 3, nheads, headdim) or (batch_size, seqlen, num_heads_q + 2 * num_heads_kv, headdim)
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        return_attn_probs: bool. Whether to return the attention probabilities.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen).
    """
    return FlashAttnQKVPackedFunc.apply(
        qkv,
        softmax_scale,
        causal,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        deterministic,
        num_heads_q,
        sm_margin,
        return_attn_probs,
    )



# ---- shape-based dual-backend routing (self-compiled FA2 kernel on d<=64) ----
# HCFLASH's d=64 short/medium sequence kernels are slower than our self-compiled
# FlashAttention-2 kernels on Mars GPU. Route those shapes to the FA2 kernel
# (forward) while keeping HCFLASH for backward (superset contract).
# Set FA3_ROUTE_D64_FA2=0 to force pure HCFLASH everywhere.
import os as _os
try:
    import flash_attn as _fa2
except ImportError:
    _fa2 = None

def _use_fa2_route(q, k, v, causal, window_size, softcap, qv,
                   q_descale, k_descale, v_descale, attention_chunk, num_splits):
    if _os.environ.get("FA3_ROUTE_D64_FA2", "1") == "0":
        return False
    if any(x is not None for x in (qv, q_descale, k_descale, v_descale)):
        return False
    if window_size != (-1, -1) or softcap != 0.0 or attention_chunk != 0 or num_splits != 1:
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    d = q.shape[-1]
    seqlen = q.shape[1]
    # Per-shape route table (Mars GPU sweep, fp16, 24 shapes):
    #   d=64: FA2 kernel wins across all sequence lengths (up to +25 TFLOPS)
    #   d=128, S<=4096: FA2 kernel wins (up to +25 TFLOPS, esp. causal S1024)
    #   d=128, S>=8192: HCFLASH wins (+1..2 TFLOPS)
    if d == 64:
        return True
    if d == 128 and seqlen <= 4096:
        return True
    return False

class _Fa2RoutedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, softmax_scale, causal):
        out, lse, _ = _fa2.flash_attn_func(q, k, v, softmax_scale=softmax_scale,
                                               causal=causal, return_attn_probs=True)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _flash_attn_backward(
            dout, q, k, v, out, lse,
            softmax_scale=ctx.softmax_scale, is_causal=ctx.causal,
        )
        return dq, dk, dv, None, None

def flash_attn_func(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    """
    dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k: (batch_size, seqlen, nheads_k, headdim)
        v: (batch_size, seqlen, nheads_k, headdim_v)
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen).
    """
    if _use_fa2_route(q, k, v, causal, window_size, softcap, qv,
                      q_descale, k_descale, v_descale, attention_chunk, num_splits):
        sc = softmax_scale if softmax_scale is not None else q.shape[-1] ** (-0.5)
        if not (q.requires_grad or k.requires_grad or v.requires_grad) or not torch.is_grad_enabled():
            out, lse, _ = _fa2.flash_attn_func(q, k, v, softmax_scale=sc,
                                                 causal=causal, return_attn_probs=True)
        else:
            out, lse = _Fa2RoutedFunc.apply(q, k, v, sc, causal)
        # FA2 lse is [B, H, S] (matches FA3 dense return_attn_probs contract)
        return (out, lse) if return_attn_probs else out
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
    )



def _use_fa2_varlen_route(q, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                          window_size, softcap, qv, q_descale, k_descale, v_descale,
                          seqused_q, seqused_k, attention_chunk, num_splits):
    if _os.environ.get("FA3_ROUTE_D64_FA2", "1") == "0":
        return False
    if any(x is not None for x in (qv, q_descale, k_descale, v_descale, seqused_q, seqused_k)):
        return False
    if window_size != (-1, -1) or softcap != 0.0 or attention_chunk != 0 or num_splits != 1:
        return False
    if not (q.is_cuda and cu_seqlens_q is not None and cu_seqlens_k is not None):
        return False
    d = q.shape[-1]
    sq = max_seqlen_q or 0
    sk = max_seqlen_k or 0
    # Conservative varlen route table: only shapes where self-compiled FA2 wins by >5 TFLOPS
    if d == 64 and sq <= 512 and sk <= 512: return True
    if d == 64 and sq <= 4096 and sk <= 4096: return True  # c0 S1024/2048/4096 + c1 S4096
    if d == 128 and sq <= 2048 and sk <= 2048: return True
    return False

class _Fa2VarlenRoutedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                softmax_scale, causal):
        out, lse, _ = _fa2.flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale=softmax_scale, causal=causal, return_attn_probs=True)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv = _flash_attn_backward(
            dout, q, k, v, out, lse,
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=ctx.max_seqlen_q, max_seqlen_k=ctx.max_seqlen_k,
            softmax_scale=ctx.softmax_scale, is_causal=ctx.causal,
        )
        return (dq, dk, dv) + (None,) * 7

def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    """
    Variable-length sequence variant of flash_attn_func. Sequences are packed into a 1D tensor
    and boundaries are specified via cu_seqlens (cumulative sequence lengths).

    Arguments:
        q: (total_q, nheads, headdim)
        k: (total_k, nheads_k, headdim)
        v: (total_k, nheads_k, headdim_v)
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. Cumulative lengths of queries.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. Cumulative lengths of keys.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        seqused_k: (batch_size,), dtype torch.int32. Actual (unpadded) key lengths,
            for k buffers allocated longer than needed. (seqused_q is not supported
            by the HCFLASH backend.)
        return_attn_probs: bool. Whether to return the attention probabilities.
    Return:
        out: (total_q, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q).
    """
    if _use_fa2_varlen_route(q, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                             window_size, softcap, qv, q_descale, k_descale, v_descale,
                             seqused_q, seqused_k, attention_chunk, num_splits):
        sc = softmax_scale if softmax_scale is not None else q.shape[-1] ** (-0.5)
        if not (q.requires_grad or k.requires_grad or v.requires_grad) or not torch.is_grad_enabled():
            out, lse, _ = _fa2.flash_attn_varlen_func(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                softmax_scale=sc, causal=causal, return_attn_probs=True)
        else:
            out, lse = _Fa2VarlenRoutedFunc.apply(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, sc, causal)
        return (out, lse) if return_attn_probs else out
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
    )


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    cache_leftpad=None,
    page_table=None,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    max_seqlen_q=None,
    rotary_seqlens=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
):
    """
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from the
    previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no page_table,
            or (num_blocks, page_size, nheads_k, headdim) if there's a page_table.
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim_v) if there's no page_table,
            or (num_blocks, page_size, nheads_k, headdim_v) if there's a page_table.
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim_v). Similar to k.
        qv [optional]: (batch_size, seqlen, nheads, headdim_v)
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2).
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2).
        cache_seqlens: int, or (batch_size,), dtype torch.int32.
        cache_batch_idx: (batch_size,), dtype torch.int32.
        cache_leftpad: (batch_size,), dtype torch.int32.
        page_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. Default to 1 / sqrt(headdim).
        causal: bool.
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        num_splits: int. If 0, use a heuristic to automatically determine the number of splits.
        return_softmax_lse: bool.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen).
        With return_softmax_lse=True the return is a 4-tuple
        (out, softmax_lse, out_accum, softmax_lse_accum); with num_splits > 1 the
        accumulators hold the real per-split fp32 partial sums.
    """
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    if cu_seqlens_q is not None or cu_seqlens_k_new is not None or rotary_seqlens is not None:
        raise NotImplementedError(
            "the varlen-decode surface (cu_seqlens_q / cu_seqlens_k_new / rotary_seqlens) "
            "is not supported by the HCFLASH backend."
        )
    if cache_leftpad is not None:
        raise NotImplementedError(
            "cache_leftpad is not supported by the HCFLASH backend: the C API "
            "never reads the extend-parameter leftpad into the kernel params, "
            "so it would be silently ignored."
        )
    if (rotary_cos is not None or rotary_sin is not None) and (k is None or v is None):
        raise RuntimeError(
            "If rotary cos/sin are provided, new key / value to be appended to KV cache must also be provided"
        )
    if softmax_scale is None:
        softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (q.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)
    if cache_seqlens is not None and cache_seqlens.dtype != torch.int32:
        raise RuntimeError("seqused_k must have dtype int32")
    out, softmax_lse, out_accum, softmax_lse_accum = _flash_attn_forward(
        q,
        k_cache,
        v_cache,
        k,
        v,
        qv,
        None,  # out
        cu_seqlens_q,
        None,  # cu_seqlens_k
        cu_seqlens_k_new,
        None,  # seqused_q
        cache_seqlens,
        max_seqlen_q,
        None,  # max_seqlen_k
        page_table,
        cache_batch_idx,
        cache_leftpad,
        rotary_cos,
        rotary_sin,
        rotary_seqlens,
        q_descale, k_descale, v_descale,
        softmax_scale,
        causal=causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        attention_chunk=attention_chunk,
        softcap=softcap,
        rotary_interleaved=rotary_interleaved,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
    )
    return (out, softmax_lse, out_accum, softmax_lse_accum) if return_softmax_lse else out


def flash_attn_combine(out_partial, lse_partial, out=None, out_dtype=None):
    """Combine partial attention outputs (split over the KV dimension).

    Pure-torch implementation following the upstream FA4 combine semantics
    (the HCFLASH C API has no mha_combine entry):
        out_partial: (num_splits, batch, seqlen, nheads, headdim) or
                     (num_splits, total_q, nheads, headdim) for varlen
        lse_partial: (num_splits, batch, seqlen, nheads) or
                     (num_splits, total_q, nheads) (log-sum-exp per split)
    Returns (out, lse) where lse = logsumexp over splits and
    out = sum_s exp(lse_s - lse) * out_partial_s.
    """
    if out_partial.dim() not in (4, 5):
        raise AssertionError("out_partial must have 4 or 5 dimensions")
    out_dtype = out_dtype if out_dtype is not None else out_partial.dtype
    lse = torch.logsumexp(lse_partial.float(), dim=0)
    scale = torch.exp(lse_partial.float() - lse.unsqueeze(0))
    scale = torch.where(torch.isinf(scale) | torch.isnan(scale),
                        torch.zeros_like(scale), scale)
    combined = (scale.unsqueeze(-1) * out_partial.float()).sum(dim=0)
    if out is None:
        out = combined.to(out_dtype)
    else:
        out.copy_(combined.to(out.dtype))
    return out, lse


def get_scheduler_metadata(
    batch_size, max_seqlen_q, max_seqlen_k, num_heads_q, num_heads_kv, headdim,
    cache_seqlens,
    qkv_dtype=torch.bfloat16,
    headdim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_k_new=None,
    cache_leftpad=None,
    page_size=None,
    max_seqlen_k_new=0,
    causal=False,
    window_size=(-1, -1),
    attention_chunk=0,
    has_softcap=False,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
):
    raise NotImplementedError("get_scheduler_metadata requires C++ mha_fwd_get_scheduler_metadata")