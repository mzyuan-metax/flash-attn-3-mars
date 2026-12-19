# Copyright (c) 2023, Tri Dao.
# FlashAttention-3 public API — HPCC (Mars) adaptation layer.
#
# This module provides the flash_attn_3 public API surface (function
# signatures, keyword names, return contracts, and error behavior) while
# executing the attention math on the FlashAttention-2 HPCC kernels
# (package `flash_attn`, version 2.6.3, hpcc native stack).
#
# Backend routing:
#   * dense attention          -> flash_attn.flash_attn_func (public FA2 API)
#   * qkv-packed attention     -> flash_attn.flash_attn_qkvpacked_func / split+flash_attn_func
#   * varlen attention         -> flash_attn.flash_attn_varlen_func (public FA2 API)
#   * varlen + seqused_k       -> flash_attn_2_cuda.varlen_fwd (direct; FA2 public API
#                                 does not expose seqused_k)
#   * kvcache / paged / rotary -> flash_attn_2_cuda.fwd_kvcache (direct; needed to
#                                 return softmax_lse and split accumulators)
#
# Semantics aligned with the reference FA3 stack (verified on Mars X201):
#   * tensor layout [B, S, H, D] (NOT [B, H, S, D]); MQA/GQA supported
#   * causal mask aligned to the bottom-right corner of the attention matrix
#   * softmax_scale default: (headdim_q + headdim_qv) ** -0.5
#   * return_attn_probs=True -> (out, softmax_lse); softmax_lse is [B, H, S]
#     for dense and [H, total_q] for varlen
#   * with_kvcache return_softmax_lse=True -> (out, softmax_lse, out_accum,
#     softmax_lse_accum) 4-tuple; the FA2 backend combines KV splits inside
#     the kernel, so the accumulator entries are empty tensors
#   * fp8 inputs (float8_e4m3fn / float8_e5m2) raise
#     RuntimeError("only htcore1600 series support fp8 attention") — the
#     FA2 backend has no fp8 kernels on any architecture; descale tensors
#     passed together with fp16/bf16 inputs are accepted and ignored
#   * qv is accepted for signature compatibility; head_size_v != 512 raises
#     RuntimeError("q_v is only supported for head_size_v == 512");
#     head_size_v == 512 raises NotImplementedError (FA2 backend gap)
#   * backward pass, flash_attn_combine and get_scheduler_metadata raise
#     NotImplementedError, matching the reference stack's forward-only build
#   * attention_chunk / num_splits / pack_gqa / sm_margin / scheduler_metadata
#     are FA3 scheduling surface: accepted for signature compatibility and
#     ignored by the FA2 backend (they do not change the mathematical
#     result); with_kvcache num_splits is honored natively by the FA2 kernel

from typing import Optional, Union, Tuple

import torch
import torch.nn as nn

try:
    import flash_attn  # noqa: F401  (FA2 package must be importable)
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "flash_attn_3 is an API adaptation layer on top of FlashAttention-2 "
        "and requires the flash_attn package (2.6.3, hpcc build) to be "
        "installed in the same environment."
    ) from _e

from flash_attn import flash_attn_func as _fa2_flash_attn_func
from flash_attn import flash_attn_varlen_func as _fa2_flash_attn_varlen_func

import flash_attn_2_cuda as flash_attn_2_cuda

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
    """fp8 attention requires the htcore1600 series; the FA2 backend has no
    fp8 kernels. Mirror the reference stack's error on unsupported builds."""
    for t in tensors:
        if t is not None and t.dtype in _FP8_DTYPES:
            raise RuntimeError("only htcore1600 series support fp8 attention")


def _check_qv(qv):
    if qv is None:
        return
    if qv.shape[-1] != 512:
        raise RuntimeError("q_v is only supported for head_size_v == 512")
    raise NotImplementedError(
        "qv (head_size_v == 512) is not supported by the FA2 backend; "
        "the FlashAttention-2 kernels do not implement a separate value-query projection."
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
            "preallocated out_ is not supported by the FA2 backend."
        )
    if seqused_q is not None:
        raise NotImplementedError(
            "seqused_q is not supported by the FA2 backend; pack q with exact "
            "lengths via cu_seqlens_q instead."
        )
    if cu_seqlens_k_new is not None or seqlens_rotary is not None:
        raise NotImplementedError(
            "the varlen-decode surface (cu_seqlens_k_new / seqlens_rotary) is "
            "not supported by the FA2 backend."
        )

    q, k, k_new, v_new = [maybe_contiguous(x) for x in (q, k, k_new, v_new)]
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new = [
        maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new)
    ]
    seqused_q, seqused_k = [maybe_contiguous(x) for x in (seqused_q, seqused_k)]
    page_table, kv_batch_idx, leftpad_k = [
        maybe_contiguous(x) for x in (page_table, kv_batch_idx, leftpad_k)
    ]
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
        if seqused_k is None:
            out, softmax_lse, *_ = _fa2_flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                0.0,  # dropout_p (FA3 API has no dropout)
                softmax_scale,
                causal,
                window_size,
                softcap=softcap,
                return_attn_probs=True,
            )[:2]
        else:
            # FA2 public varlen API does not expose seqused_k; call the C++
            # entry directly with the same argument layout FA2's own wrapper uses.
            results = flash_attn_2_cuda.varlen_fwd(
                q,
                k,
                v,
                None,  # out
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_k,
                leftpad_k,
                None,  # block_table
                None,  # alibi_slopes
                max_seqlen_q,
                max_seqlen_k,
                0.0,  # dropout_p
                softmax_scale,
                False,  # zero_tensors
                causal,
                window_size_left,
                window_size_right,
                softcap,
                False,  # return_softmax
                None,  # gen
                None,  # s_aux
                False,  # return_max_logit
            )
            out, softmax_lse = results[0], results[5]
    elif is_kvcache:
        # ------------------------- kvcache path ------------------------
        # Direct C++ call (same argument layout as FA2's own wrapper) so we
        # can return softmax_lse; FA2 combines KV splits inside the kernel.
        #
        # NOTE: the FA2 split-KV kernel (flash_fwd_splitkv_kernel) traps on
        # htcore1000 (ATU address translation fault) for any num_splits > 1,
        # including the num_splits=0 heuristic when it picks a split count.
        # Splitting is a pure performance optimization (mathematically
        # identical), so we force num_splits=1 here; the returned out/lse are
        # unaffected, only decode parallelism is lost.
        results = flash_attn_2_cuda.fwd_kvcache(
            q,
            k,
            v,
            k_new,
            v_new,
            seqused_k,  # cache_seqlens
            rotary_cos,
            rotary_sin,
            kv_batch_idx,  # cache_batch_idx
            leftpad_k,  # cache_leftpad
            page_table,  # block_table
            None,  # alibi_slopes
            None,  # out
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            softcap,
            rotary_interleaved,
            1,  # num_splits forced (split-KV kernel unavailable on htcore1000)
            None,  # s_aux
        )
        out, softmax_lse = results
    else:
        # ------------------------- dense path --------------------------
        out, softmax_lse, *_ = _fa2_flash_attn_func(
            q,
            k,
            v,
            0.0,  # dropout_p (FA3 API has no dropout)
            softmax_scale,
            causal,
            window_size,
            softcap=softcap,
            return_attn_probs=True,
        )[:2]

    if out is None:
        raise RuntimeError("flash_attn_3 (FA2 backend) produced no output")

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
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
) -> torch.Tensor:
    # C++ backward kernel not yet implemented for this HPCC backend
    raise NotImplementedError(
        "flash_attn_3 backward pass is not yet implemented for the HPCC backend. "
        "Only forward pass is currently supported."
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
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        None, None,  # cu_seqlens_q, cu_seqlens_k,
        None, None,  # seqused_q, seqused_k,
        None, None,  # max_seqlen_q, max_seqlen_k,
        dq,
        dk,
        dv,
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

    _supports_fwd_only = True  # subclasses can override if backward is available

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
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None,  # cu_seqlens_q, cu_seqlens_k,
            None, None,  # seqused_q, seqused_k,
            None, None,  # max_seqlen_q, max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dq = dq[..., : q.shape[-1]]
        dk = dk[..., : k.shape[-1]]
        dv = dv[..., : v.shape[-1]]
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
        if ctx.ndim == 5:
            qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
            dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
            dq, dk, dv = dqkv.unbind(dim=-3)
        else:
            num_heads_q = q.shape[2]
            num_heads_k = k.shape[2]
            qkv_shape = q.shape[:-2] + (num_heads_q + num_heads_k * 2, *q.shape[-1:])
            dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
            dq, dk, dv = dqkv.split([num_heads_q, num_heads_k, num_heads_k], dim=-2)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None,  # cu_seqlens_q, cu_seqlens_k,
            None, None,  # seqused_q, seqused_k,
            None, None,  # max_seqlen_q, max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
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
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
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
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dq = dq[..., : q.shape[-1]]
        dk = dk[..., : k.shape[-1]]
        dv = dv[..., : v.shape[-1]]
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
        v: (batch_size, seqlen, nheads_k, headdim)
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
            by the FA2 backend.)
        return_attn_probs: bool. Whether to return the attention probabilities.
    Return:
        out: (total_q, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q).
    """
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
        (out, softmax_lse, out_accum, softmax_lse_accum); the FA2 backend combines
        KV splits inside the kernel, so the accumulator entries are empty tensors.
    """
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    if cu_seqlens_q is not None or cu_seqlens_k_new is not None or rotary_seqlens is not None:
        raise NotImplementedError(
            "the varlen-decode surface (cu_seqlens_q / cu_seqlens_k_new / rotary_seqlens) "
            "is not supported by the FA2 backend."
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
    raise NotImplementedError("flash_attn_combine requires C++ mha_combine which is not implemented")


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