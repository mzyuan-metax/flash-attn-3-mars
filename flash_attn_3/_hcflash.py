# Copyright (c) 2023, Tri Dao.
# HCFLASH (libhcFlashAttn.so) ctypes backend for the flash_attn_3 public API.
#
# The Mars HTHPCC SDK ships a torch-independent C attention library
# (HCFLASH 2.0.0, `libhcFlashAttn.so`, header `<hpcc>/include/flash_attn/
# flash_attn.h`, package `hcflashattn`) whose kernels are native htcore
# (htcore1000/htcore1500) flash-attention implementations. This module binds
# that C API through ctypes — no compilation, no torch C++ extension — and
# exposes the three entry points the flash_attn_3 interface layer routes to:
#
#   hc_fwd          -> mha_fwd          (dense)
#   hc_varlen_fwd   -> mha_varlen_fwd   (variable length, + seqused_k)
#   hc_fwd_kvcache  -> mha_fwd_kvcache  (decode / paged / append / rotary /
#                                        split-KV with accumulators)
#   hc_bwd          -> mha_bwd          (dense backward)
#   hc_varlen_bwd   -> mha_varlen_bwd   (varlen backward)
#
# Conventions handled here (mirroring the vendor C API contract, verified on
# Mars GPU / htcore1000):
#   * q/k/v layout [B, S, H, D] (varlen: [total, H, D]); MQA/GQA via
#     num_heads_q % num_heads_k == 0
#   * head dims must be multiples of 8 at the C boundary — tensors with
#     D % 8 != 0 are zero-padded here and outputs sliced back (mathematically
#     neutral: padded head-dim entries contribute 0 to QK and to the output)
#   * softmax_lse is always computed (the C API requires a non-null lse
#     tensor); dense/kvcache lse is [B, H, Sq] fp32, varlen lse is written by
#     the kernel as [B, H, max_seqlen_q] and gathered here to the FA3
#     contract layout [H, total_q]
#   * causal masks are bottom-right aligned (kernel semantics; matches the
#     FA3 contract for seqlen_q != seqlen_k)
#   * softcap is passed through the C "extend parameter" struct and uses the
#     documented tanh-cap semantics: tanh(qk*scale/softcap)*softcap
#   * kvcache split-KV: num_splits in [1, 128]; num_splits < 1 triggers the
#     exported compute_num_splits heuristic; num_splits > 1 requires the
#     caller-provided fp32 accumulators (returned to the caller as the FA3
#     (out_accum, softmax_lse_accum) contract entries)
#   * k/v append: the kernel writes k_new/v_new into k_cache/v_cache at
#     cache_seqlens *in place* and attends over the updated cache (verified:
#     cache region beyond cache_seqlens equals k_new/v_new after the call)
#   * leftpad_k: the C API never reads the extend-parameter leftpad into the
#     kernel params (params.leftpad_k is unconditionally null), so it is a
#     no-op at this layer; callers must not rely on it
#   * dropout is not part of the FA3 API; p_dropout is always 0.0
#   * fp8: the C API supports fp16/bf16 only (the fp8 gate lives in the
#     interface layer, matching the reference stack's error contract)

import ctypes
import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

HCFLASH_VERSION = 2 * 10000  # HCFLASH 2.0.0 (SDK 3.10.2.x)

# hcflashattnDataType_t
_FP16, _BF16, _INT8, _INT32, _INT64, _FP32, _FP64, _NONE = range(8)

_DTYPES = {
    torch.float16: _FP16,
    torch.bfloat16: _BF16,
    torch.int32: _INT32,
    torch.int64: _INT64,
    torch.float32: _FP32,
}

_STATUS_NAMES = {
    0: "HCFLASHATTN_STATUS_SUCCESS",
    1: "HCFLASHATTN_STATUS_FAILED",
    2: "HCFLASHATTN_STATUS_ILLEGAL_PARAMETER",
    3: "HCFLASHATTN_STATUS_ILLEGAL_TENSOR",
    4: "HCFLASHATTN_STATUS_ILLEGAL_NUM_SPLITS",
    5: "HCFLASHATTN_STATUS_ILLEGAL_SPLIT_PARA",
}


class HCFlashError(RuntimeError):
    """Raised when the HCFLASH C API returns a non-success status."""


class HCFlashNotFound(ImportError):
    """Raised when libhcFlashAttn.so cannot be located/loaded."""


def _lib_candidates():
    paths = []
    env = os.environ.get("HCFLASH_LIB")
    if env:
        paths.append(env)
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    for d in ld_path.split(os.pathsep):
        if d:
            paths.append(os.path.join(d, "libhcFlashAttn.so"))
    paths += [
        "/opt/hpcc/lib/libhcFlashAttn.so",
        "/opt/hpcc/lib64/libhcFlashAttn.so",
    ]
    return paths


class _ExtendParam(ctypes.Structure):
    """struct HcFlashExtendParameter { float softcap; Tensor_t leftpad_k_;
    Tensor_t block_table_; int version; }"""

    _fields_ = [
        ("softcap", ctypes.c_float),
        ("leftpad_k_", ctypes.c_void_p),
        ("block_table_", ctypes.c_void_p),
        ("version", ctypes.c_int),
    ]


class _HCFlashLib:
    """Lazily-loaded ctypes wrapper around libhcFlashAttn.so."""

    def __init__(self):
        self.lib = None
        self.path = None

    def load(self):
        if self.lib is not None:
            return self.lib
        last_err = None
        for path in _lib_candidates():
            try:
                lib = ctypes.CDLL(path)
            except OSError as e:
                last_err = e
                continue
            self._declare(lib)
            self.lib = lib
            self.path = path
            return lib
        raise HCFlashNotFound(
            "flash_attn_3 requires the Mars HTHPCC HCFLASH attention library "
            "(libhcFlashAttn.so, package hcflashattn; typically "
            "/opt/hpcc/lib/libhcFlashAttn.so). Set HCFLASH_LIB to override. "
            f"Last error: {last_err}"
        )

    def _declare(self, lib):
        P = ctypes.c_void_p
        for name in ("make_tensor1d", "make_tensor2d", "make_tensor3d",
                     "make_tensor4d", "make_tensor5d"):
            getattr(lib, name).restype = P
        lib.make_tensor1d.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.make_tensor2d.argtypes = [P, ctypes.c_int] + [ctypes.c_int] * 4
        lib.make_tensor3d.argtypes = [P, ctypes.c_int] + [ctypes.c_int] * 6
        lib.make_tensor4d.argtypes = [P, ctypes.c_int] + [ctypes.c_int] * 8
        lib.make_tensor5d.argtypes = [P, ctypes.c_int] + [ctypes.c_int] * 10
        lib.release_tensor.argtypes = [P]
        lib.release_extend_param.argtypes = [P]
        lib.set_extend_parameter_softcap.argtypes = [P, ctypes.c_float]

        # mha_fwd(batch, seqlen_q, num_heads_q, seqlen_k, num_heads_k,
        #         head_size_og, q, k, v, out, alibi, mask, lse, p, rng,
        #         p_dropout, scale, causal, wl, wr, stream, extend)
        lib.mha_fwd.restype = ctypes.c_int
        lib.mha_fwd.argtypes = (
            [ctypes.c_int64] * 6 + [P] * 9
            + [ctypes.c_float, ctypes.c_float, ctypes.c_bool,
               ctypes.c_int, ctypes.c_int, P, P]
        )
        # mha_varlen_fwd(batch, total_q, num_heads_q, total_k, num_heads_k,
        #                 head_size_og, q, k, v, out, cu_q, cu_k, seqused_k,
        #                 alibi, lse, p, rng, max_sq, max_sk, p_dropout, scale,
        #                 causal, wl, wr, stream, extend)
        lib.mha_varlen_fwd.restype = ctypes.c_int
        lib.mha_varlen_fwd.argtypes = (
            [ctypes.c_int64] * 6 + [P] * 11
            + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
               ctypes.c_bool, ctypes.c_int, ctypes.c_int, P, P]
        )
        # mha_fwd_kvcache(q, kcache, vcache, k, v, seqlens_k, rc, rs,
        #                 cache_batch_idx, block_table, alibi, lse, out,
        #                 scale, causal, wl, wr, rotary_interleaved, stream,
        #                 num_splits, lse_accum, out_accum, extend)
        lib.mha_fwd_kvcache.restype = ctypes.c_int
        lib.mha_fwd_kvcache.argtypes = (
            [P] * 13
            + [ctypes.c_float, ctypes.c_bool, ctypes.c_int, ctypes.c_int,
               ctypes.c_bool, P, ctypes.c_int, P, P, P]
        )
        # mha_bwd(batch, seqlen_q, num_heads_q, seqlen_k, num_heads_k,
        #         head_size_og, dout, q, k, v, out, softmax_d, lse, dq, dk,
        #         dv, dq_accum, alibi, mask, rng, p_dropout, scale, causal,
        #         wl, wr, deterministic, stream, extend)
        lib.mha_bwd.restype = ctypes.c_int
        lib.mha_bwd.argtypes = (
            [ctypes.c_int64] * 6 + [P] * 14
            + [ctypes.c_float, ctypes.c_float, ctypes.c_bool,
               ctypes.c_int, ctypes.c_int, ctypes.c_bool, P, P]
        )
        # mha_varlen_bwd(batch, total_q, num_heads_q, total_k, num_heads_k,
        #                 head_size_og, dout, q, k, v, out, softmax_d, lse,
        #                 dq, dk, dv, dq_accum, cu_q, cu_k, alibi, rng,
        #                 max_sq, max_sk, p_dropout, scale, causal, wl, wr,
        #                 deterministic, stream, extend)
        lib.mha_varlen_bwd.restype = ctypes.c_int
        lib.mha_varlen_bwd.argtypes = (
            [ctypes.c_int64] * 6 + [P] * 15
            + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
               ctypes.c_bool, ctypes.c_int, ctypes.c_int, ctypes.c_bool, P, P]
        )
        lib.compute_num_splits.restype = ctypes.c_int
        lib.compute_num_splits.argtypes = [ctypes.c_int] * 5
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc.restype = P
        libc.malloc.argtypes = [ctypes.c_size_t]
        self._libc = libc

    # -- tensor wrapping ---------------------------------------------------
    def wrap(self, t: Optional[torch.Tensor]):
        """torch tensor -> Tensor_t (caller must release_tensor)."""
        if t is None:
            return None
        lib = self.lib
        P = ctypes.c_void_p
        dims = list(t.shape)
        strides = list(t.stride())
        dt = _DTYPES.get(t.dtype)
        if dt is None:
            raise HCFlashError(f"unsupported dtype for HCFLASH: {t.dtype}")
        ptr = P(t.data_ptr())
        n = len(dims)
        if n == 1:
            return lib.make_tensor1d(ptr, dt, dims[0], strides[0])
        if n == 2:
            return lib.make_tensor2d(ptr, dt, dims[0], dims[1], strides[0], strides[1])
        if n == 3:
            return lib.make_tensor3d(ptr, dt, *dims, *strides)
        if n == 4:
            return lib.make_tensor4d(ptr, dt, *dims, *strides)
        if n == 5:
            return lib.make_tensor5d(ptr, dt, *dims, *strides)
        raise HCFlashError(f"unsupported tensor rank for HCFLASH: {n}")

    def wrap_all(self, tensors):
        return [self.wrap(t) for t in tensors]

    @staticmethod
    def release(handles):
        lib = _LIB.lib
        for h in handles:
            if h:
                lib.release_tensor(h)

    def make_extend_param(self, softcap: float):
        """malloc'd HcFlashExtendParameter (released via release_extend_param)."""
        ptr = self._libc.malloc(ctypes.sizeof(_ExtendParam))
        if not ptr:
            raise HCFlashError("malloc of HcFlashExtendParameter failed")
        ep = ctypes.cast(ptr, ctypes.POINTER(_ExtendParam)).contents
        ep.softcap = float(softcap)
        ep.leftpad_k_ = None
        ep.block_table_ = None
        ep.version = HCFLASH_VERSION
        return ptr

    @staticmethod
    def check_status(ret: int, what: str):
        if ret != 0:
            raise HCFlashError(
                f"{what} failed: {_STATUS_NAMES.get(ret, f'status {ret}')} ({ret})"
            )


_LIB = _HCFlashLib()


def hcflash_info() -> str:
    """Human-readable backend info (for diagnostics/tests)."""
    try:
        lib = _LIB.load()
        return f"libhcFlashAttn.so @ {_LIB.path} (HCFLASH {HCFLASH_VERSION // 10000}.{(HCFLASH_VERSION // 100) % 100})"
    except HCFlashNotFound as e:
        return f"unavailable: {e}"


def hcflash_available() -> bool:
    try:
        _LIB.load()
        return True
    except HCFlashNotFound:
        return False


# ------------------------------- helpers ---------------------------------

def _round_multiple(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _head_size_rounded(d: int) -> int:
    """Mirror of the C API's kernel head-dim selection (224 has no kernel)."""
    r = _round_multiple(d, 32)
    return 256 if r == 224 else r


def _stream():
    return torch.cuda.current_stream().cuda_stream


def _lastdim_contig(t):
    """The HCFLASH C API requires stride(-1) == 1 (make_tensorNd rejects
    other layouts with a null Tensor_t). Autograd may hand backward a
    gradient with an expanded/non-unit last-dim stride (e.g. `o.sum()
    .backward()`), and ctx-saved inputs may be the user's original
    non-contiguous tensors -- normalize defensively."""
    if t is None:
        return None
    return t.contiguous() if t.stride(-1) != 1 else t


def _device_of(t: torch.Tensor):
    return torch.device(t.device)


# -------------------------------- forward --------------------------------

def hc_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense forward. q [B,Sq,H,D], k/v [B,Sk,HK,D] -> (out [B,Sq,H,D],
    lse [B,H,Sq] fp32)."""
    lib = _LIB.load()
    q, k, v = _lastdim_contig(q), _lastdim_contig(k), _lastdim_contig(v)
    B, Sq, H, D = q.shape
    Sk, HK = k.shape[1], k.shape[2]
    D8 = _round_multiple(D, 8)
    padded = D8 != D
    if padded:
        q = F.pad(q, (0, D8 - D))
        k = F.pad(k, (0, D8 - D))
        v = F.pad(v, (0, D8 - D))
    out = torch.empty_like(q)
    lse = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
    hs = _LIB.wrap_all([q, k, v, out, lse])
    ep = None
    if softcap > 0.0:
        ep = _LIB.make_extend_param(softcap)
    try:
        with torch.cuda.device(q.device):
            ret = lib.mha_fwd(
                B, Sq, H, Sk, HK, D8,
                hs[0], hs[1], hs[2], hs[3],
                None, None, hs[4], None, None,  # alibi, mask, lse, p, rng
                0.0, float(softmax_scale), bool(causal),
                int(window_size[0]), int(window_size[1]),
                ctypes.c_void_p(_stream()),
                ep,
            )
    finally:
        _LIB.release(hs)
        if ep:
            lib.release_extend_param(ep)
    _LIB.check_status(ret, "mha_fwd")
    if padded:
        out = out[..., :D]
    return out, lse


def hc_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Varlen forward. q [total_q,H,D], k/v [total_k,HK,D] -> (out [total_q,
    H,D], lse [H,total_q] fp32; the FA3 contract layout gathered from the
    kernel's [B,H,max_seqlen_q] layout)."""
    lib = _LIB.load()
    q, k, v = _lastdim_contig(q), _lastdim_contig(k), _lastdim_contig(v)
    B = cu_seqlens_q.numel() - 1
    total_q, H, D = q.shape
    total_k, HK = k.shape[0], k.shape[1]
    D8 = _round_multiple(D, 8)
    padded = D8 != D
    if padded:
        q = F.pad(q, (0, D8 - D))
        k = F.pad(k, (0, D8 - D))
        v = F.pad(v, (0, D8 - D))
    out = torch.empty_like(q)
    # kernel writes lse as [B, H, max_seqlen_q]
    lse_buf = torch.empty(B, H, max_seqlen_q, device=q.device, dtype=torch.float32)
    hs = _LIB.wrap_all([q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k, lse_buf])
    ep = None
    if softcap > 0.0:
        ep = _LIB.make_extend_param(softcap)
    try:
        with torch.cuda.device(q.device):
            ret = lib.mha_varlen_fwd(
                B, total_q, H, total_k, HK, D8,
                hs[0], hs[1], hs[2], hs[3],
                hs[4], hs[5], hs[6],
                None, hs[7], None, None,  # alibi, lse, p, rng
                int(max_seqlen_q), int(max_seqlen_k),
                0.0, float(softmax_scale), bool(causal),
                int(window_size[0]), int(window_size[1]),
                ctypes.c_void_p(_stream()),
                ep,
            )
    finally:
        _LIB.release(hs)
        if ep:
            lib.release_extend_param(ep)
    _LIB.check_status(ret, "mha_varlen_fwd")
    if padded:
        out = out[..., :D]
    # gather [B, H, max_seqlen_q] -> [H, total_q]
    lengths = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    batch_of = torch.repeat_interleave(
        torch.arange(B, device=q.device), lengths.to(torch.int64)
    )
    within = torch.arange(total_q, device=q.device) - cu_seqlens_q[:-1][batch_of]
    lse = lse_buf[batch_of, :, within].transpose(0, 1).contiguous()
    return out, lse


def hc_fwd_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_new: Optional[torch.Tensor],
    v_new: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    rotary_cos: Optional[torch.Tensor],
    rotary_sin: Optional[torch.Tensor],
    cache_batch_idx: Optional[torch.Tensor],
    page_table: Optional[torch.Tensor],
    softmax_scale: float,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    num_splits: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """KV-cache forward. Returns (out, lse, out_accum, lse_accum); the
    accumulators are only populated when num_splits > 1 (else empty).

    k_new/v_new (when given) are written into k_cache/v_cache in place at
    cache_seqlens and attended over (kernel semantics, verified on-device).
    """
    lib = _LIB.load()
    q = _lastdim_contig(q)
    k_cache, v_cache = _lastdim_contig(k_cache), _lastdim_contig(v_cache)
    k_new, v_new = _lastdim_contig(k_new), _lastdim_contig(v_new)
    B, Sq, H, D = q.shape
    D8 = _round_multiple(D, 8)
    padded = D8 != D
    if padded:
        q = F.pad(q, (0, D8 - D))
        k_cache = F.pad(k_cache, (0, D8 - D))
        v_cache = F.pad(v_cache, (0, D8 - D))
        if k_new is not None:
            k_new = F.pad(k_new, (0, D8 - D))
        if v_new is not None:
            v_new = F.pad(v_new, (0, D8 - D))

    paged = page_table is not None
    if paged:
        page_size = k_cache.shape[1]
        seqlen_k_eff = page_table.shape[1] * page_size
    else:
        seqlen_k_eff = k_cache.shape[1]

    if num_splits < 1:
        num_splits = lib.compute_num_splits(B, H, D8, seqlen_k_eff, Sq)
        num_splits = max(1, int(num_splits))
    if num_splits > 128:
        raise HCFlashError(f"num_splits {num_splits} > 128 not supported")

    out = torch.empty_like(q)
    lse = torch.empty(B, H, Sq, device=q.device, dtype=torch.float32)
    head_size_rounded = _head_size_rounded(D8)
    if num_splits > 1:
        lse_accum = torch.empty(num_splits, B, H, Sq, device=q.device, dtype=torch.float32)
        out_accum = torch.empty(num_splits, B, H, Sq, head_size_rounded,
                                device=q.device, dtype=torch.float32)
    else:
        lse_accum = torch.empty(0, device=q.device)
        out_accum = torch.empty(0, device=q.device)

    hs = _LIB.wrap_all([
        q, k_cache, v_cache, k_new, v_new, cache_seqlens,
        rotary_cos, rotary_sin, cache_batch_idx, page_table,
        lse, out, lse_accum if num_splits > 1 else None,
        out_accum if num_splits > 1 else None,
    ])
    ep = None
    if softcap > 0.0:
        ep = _LIB.make_extend_param(softcap)
    try:
        with torch.cuda.device(q.device):
            ret = lib.mha_fwd_kvcache(
                hs[0], hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], hs[7],
                hs[8], hs[9],
                None,  # alibi
                hs[10], hs[11],
                float(softmax_scale), bool(causal),
                int(window_size[0]), int(window_size[1]),
                bool(rotary_interleaved),
                ctypes.c_void_p(_stream()),
                int(num_splits), hs[12], hs[13],
                ep,
            )
    finally:
        _LIB.release(hs)
        if ep:
            lib.release_extend_param(ep)
    _LIB.check_status(ret, "mha_fwd_kvcache")
    if padded:
        out = out[..., :D]
        if num_splits > 1:
            out_accum = out_accum[..., :D]
    return out, lse, out_accum, lse_accum


# -------------------------------- backward --------------------------------

def _bwd_common_prep(dout, q, k, v, out, deterministic):
    """Pad head dims to a multiple of 8; compute scratch shapes. Returns
    (padded tensors, D8, D, padded_flag, sq_rounded, d_rounded)."""
    D = q.shape[-1]
    D8 = _round_multiple(max(D, v.shape[-1]), 8)
    padded = D8 != D
    if padded:
        dout = F.pad(dout, (0, D8 - D))
        q = F.pad(q, (0, D8 - D))
        k = F.pad(k, (0, D8 - D))
        v = F.pad(v, (0, D8 - D))
        out = F.pad(out, (0, D8 - D))
    return dout, q, k, v, out, D8, D, padded


def hc_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    softmax_scale: float,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense backward -> (dq [B,Sq,H,D], dk [B,Sk,HK,D], dv [B,Sk,HK,D])."""
    lib = _LIB.load()
    dout = _lastdim_contig(dout)
    q, k, v, out = _lastdim_contig(q), _lastdim_contig(k), _lastdim_contig(v), _lastdim_contig(out)
    softmax_lse = _lastdim_contig(softmax_lse)
    B, Sq, H, D = q.shape
    Sk, HK = k.shape[1], k.shape[2]
    dout, q, k, v, out, D8, D_orig, padded = _bwd_common_prep(dout, q, k, v, out, deterministic)
    if D8 > 256:
        raise HCFlashError("HCFLASH backward supports head dim <= 256")
    sq_r = _round_multiple(Sq, 128)
    d_r = _head_size_rounded(D8)
    softmax_d = torch.empty(B, H, sq_r, device=q.device, dtype=torch.float32)
    gqa = H != HK
    if deterministic:
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        nsplits = max(1, (sms + B * H - 1) // (B * H))
        dq_accum = torch.zeros(nsplits, B, sq_r, H, d_r, device=q.device, dtype=torch.float32)
    else:
        nsplits = 0
        dq_accum = torch.empty(B, sq_r, H, d_r, device=q.device, dtype=torch.float32)
    if gqa:
        dk_exp = torch.empty(B, Sk, H, D8, device=q.device, dtype=q.dtype)
        dv_exp = torch.empty(B, Sk, H, D8, device=q.device, dtype=q.dtype)
        dq = torch.empty(B, Sq, H, D8, device=q.device, dtype=q.dtype)
    else:
        dk_exp = torch.empty(B, Sk, HK, D8, device=q.device, dtype=q.dtype)
        dv_exp = torch.empty(B, Sk, HK, D8, device=q.device, dtype=q.dtype)
        dq = torch.empty(B, Sq, H, D8, device=q.device, dtype=q.dtype)
    hs = _LIB.wrap_all([dout, q, k, v, out, softmax_d, softmax_lse,
                       dq, dk_exp, dv_exp, dq_accum])
    ep = None
    if softcap > 0.0:
        ep = _LIB.make_extend_param(softcap)
    try:
        with torch.cuda.device(q.device):
            ret = lib.mha_bwd(
                B, Sq, H, Sk, HK, D8,
                hs[0], hs[1], hs[2], hs[3], hs[4], hs[5], hs[6],
                hs[7], hs[8], hs[9], hs[10],
                None, None, None,  # alibi, mask, rng
                0.0, float(softmax_scale), bool(causal),
                int(window_size[0]), int(window_size[1]),
                bool(deterministic),
                ctypes.c_void_p(_stream()),
                ep,
            )
    finally:
        _LIB.release(hs)
        if ep:
            lib.release_extend_param(ep)
    _LIB.check_status(ret, "mha_bwd")
    if gqa:
        rep = H // HK
        dk = dk_exp.view(B, Sk, HK, rep, D8).sum(dim=3)
        dv = dv_exp.view(B, Sk, HK, rep, D8).sum(dim=3)
    else:
        dk, dv = dk_exp, dv_exp
    if padded:
        dq = dq[..., :D_orig]
        dk = dk[..., :D_orig]
        dv = dv[..., :D_orig]
    return dq, dk, dv


def hc_varlen_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse_raw: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Varlen backward -> (dq [total_q,H,D], dk [total_k,HK,D],
    dv [total_k,HK,D]). softmax_lse_raw is in the FA3 contract layout
    [H, total_q] and is scattered back to the kernel's [B, H, max_seqlen_q]
    layout internally."""
    lib = _LIB.load()
    dout = _lastdim_contig(dout)
    q, k, v, out = _lastdim_contig(q), _lastdim_contig(k), _lastdim_contig(v), _lastdim_contig(out)
    softmax_lse_raw = _lastdim_contig(softmax_lse_raw)
    B = cu_seqlens_q.numel() - 1
    total_q, H, D = q.shape
    total_k, HK = k.shape[0], k.shape[1]
    # scatter lse [H, total_q] -> kernel layout [B, H, max_seqlen_q]
    lengths = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    batch_of = torch.repeat_interleave(
        torch.arange(B, device=q.device), lengths.to(torch.int64)
    )
    within = torch.arange(total_q, device=q.device) - cu_seqlens_q[:-1][batch_of]
    softmax_lse = torch.zeros(B, H, max_seqlen_q, device=q.device, dtype=torch.float32)
    softmax_lse[batch_of, :, within] = softmax_lse_raw.transpose(0, 1)
    dout, q, k, v, out, D8, D_orig, padded = _bwd_common_prep(dout, q, k, v, out, deterministic)
    if D8 > 256:
        raise HCFlashError("HCFLASH backward supports head dim <= 256")
    sq_r = _round_multiple(max_seqlen_q, 128)
    d_r = _head_size_rounded(D8)
    softmax_d = torch.zeros(B, H, sq_r, device=q.device, dtype=torch.float32)
    gqa = H != HK
    if deterministic:
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        nsplits = max(1, (sms + B * H - 1) // (B * H))
        dq_accum = torch.zeros(nsplits, B, sq_r, H, d_r, device=q.device, dtype=torch.float32)
    else:
        dq_accum = torch.empty(B, sq_r, H, d_r, device=q.device, dtype=torch.float32)
    if gqa:
        dk_exp = torch.empty(total_k, H, D8, device=q.device, dtype=q.dtype)
        dv_exp = torch.empty(total_k, H, D8, device=q.device, dtype=q.dtype)
    else:
        dk_exp = torch.empty(total_k, HK, D8, device=q.device, dtype=q.dtype)
        dv_exp = torch.empty(total_k, HK, D8, device=q.device, dtype=q.dtype)
    dq = torch.empty(total_q, H, D8, device=q.device, dtype=q.dtype)
    hs = _LIB.wrap_all([dout, q, k, v, out, softmax_d, softmax_lse,
                       dq, dk_exp, dv_exp, dq_accum, cu_seqlens_q, cu_seqlens_k])
    ep = None
    if softcap > 0.0:
        ep = _LIB.make_extend_param(softcap)
    try:
        with torch.cuda.device(q.device):
            ret = lib.mha_varlen_bwd(
                B, total_q, H, total_k, HK, D8,
                hs[0], hs[1], hs[2], hs[3], hs[4], hs[5], hs[6],
                hs[7], hs[8], hs[9], hs[10], hs[11], hs[12],
                None, None,  # alibi, rng
                int(max_seqlen_q), int(max_seqlen_k),
                0.0, float(softmax_scale), bool(causal),
                int(window_size[0]), int(window_size[1]),
                bool(deterministic),
                ctypes.c_void_p(_stream()),
                ep,
            )
    finally:
        _LIB.release(hs)
        if ep:
            lib.release_extend_param(ep)
    _LIB.check_status(ret, "mha_varlen_bwd")
    if gqa:
        rep = H // HK
        dk = dk_exp.view(total_k, HK, rep, D8).sum(dim=2)
        dv = dv_exp.view(total_k, HK, rep, D8).sum(dim=2)
    else:
        dk, dv = dk_exp, dv_exp
    if padded:
        dq = dq[..., :D_orig]
        dk = dk[..., :D_orig]
        dv = dv[..., :D_orig]
    return dq, dk, dv