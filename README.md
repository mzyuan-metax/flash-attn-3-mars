# flash-attn-3-mars

[中文版](README_CN.md)

## 1. Overview

`flash_attn_3` is the source implementation of the FlashAttention-3 public API on the Mars HTHPCC (hpcc) stack. It is backed by the HCFLASH native attention kernel library (`libhcFlashAttn.so`, an official HTHPCC SDK component with native Mars GPU kernels and a torch-independent `extern "C"` API), reached through a pure-Python `ctypes` binding with no compiled extension of its own. It preserves the upstream signatures and behavior contracts, adds native backward and `flash_attn_combine` support, and does not bundle or depend on any vendor prebuilt binary.

> Upstream API design reference: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause).

### Version

| Branch / tag | Version | Status | Notes |
|---|---|---|---|
| `main` (tag `v3.1.0`) | 3.1.0 | Supported (current) | HCFLASH native kernel backend + `flash_attn_combine` + backward (superset of reference build) |
| tag `v3.0.0-hcflash` | 3.0.0 | Supported (historical) | HCFLASH native kernel backend without `flash_attn_combine` |
| tag `v3.0.0` | 3.0.0 | Archive | Historical line: FA3 API adapter routed to FlashAttention-2 kernels (kept for self-compiled backends) |

> Release identifiers (including the SDK version) live in [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only and this README carries no SDK version number.

## 2. Features

**Supported**:
- All 6 public functions with signatures, keyword names, defaults and docstrings aligned to the reference contract; shape-based routing to HCFLASH C API (`mha_fwd`, `mha_varlen_fwd`, `mha_fwd_kvcache`).
- Dense and varlen forward: MQA/GQA, causal (bottom-right aligned), sliding window, softcap (`tanh`-cap semantics), `return_attn_probs` → `(out, lse)`, qkvpacked (5d and 4d GQA-packed), varlen `seqused_k` and `cu_seqlens_q != cu_seqlens_k`.
- `flash_attn_with_kvcache`: paged KV (`page_table`), `cache_batch_idx`, interleaved/non-interleaved rotary, in-place k/v append into cache, **split-KV (`num_splits` 1..128, or 0 heuristic, with real fp32 accumulators)**, `return_softmax_lse` 4-tuple.
- **Backward propagation** (dense / varlen / qkvpacked, fp16/bf16, causal, GQA, softcap, deterministic) via `mha_bwd` / `mha_varlen_bwd` — a superset of the vendor reference build on this platform, which is forward-only.
- `flash_attn_combine` (`out_partial` / `lse_partial` split merge, pure torch, upstream semantics) — also a superset.
- Error-contract parity for unsupported inputs (fp8 gate, `qv` gate, rotary without k/v, cache_seqlens dtype, unsupported-entry `NotImplementedError` messages). Scheduling-hint parameters (`attention_chunk`, dense/varlen `num_splits`, `pack_gqa`, `sm_margin`, `scheduler_metadata`) are accepted and ignored.

**Unsupported / known limitations** (full lists and reasons in [api-coverage.md](mars/reports/api-coverage.md) and [ops-coverage.md](mars/reports/ops-coverage.md)):
- FP8 inputs are not supported on any architecture (HCFLASH kernels support fp16/bf16 only); fp32 attention is not supported.
- `qv` (`head_size_v != 512` rejected; `== 512` unimplemented), varlen `seqused_q`, varlen-decode inputs of `with_kvcache` (`cu_seqlens_q`/`cu_seqlens_k_new`/`rotary_seqlens`), `cache_leftpad` (dead parameter in the C API — explicitly rejected), and `get_scheduler_metadata` (no C API entry point).
- Head dimensions: forward ≤ 512, backward ≤ 256, multiples of 8 (internally rounded up to 32).
- `num_splits` on dense/varlen is a scheduling no-op (C API uses 1 internally; kvcache `num_splits` is honored).

## 3. Functionality

Core capabilities:
- Training (fwd + bwd) and inference (kvcache decode / paged KV / split-KV) attention via the FA3 public API.
- Drop-in compatibility with code written against `flash_attn_3` on Mars, including explicit, safe errors where the backend cannot honor a parameter.
- Pure-Python `py3-none-any` wheel; kernels come from the SDK's HCFLASH library at runtime (lazy-loaded via `ctypes`).
- Alternative self-compiled kernel backend via the `v3.0.0` tag (FA3 API adapter over self-compiled FA2 kernels, zero vendor binaries).

**Test coverage** (only categories applicable to this operator library are listed; per-item data in [AGENTS.md](AGENTS.md) §4–§5 and [ops/REPORT.md](mars/ops/REPORT.md)):

| Category | Coverage | List |
|---|---|---|
| Function APIs | 5/6 (83%) | [api-coverage.md](mars/reports/api-coverage.md) |
| Operators | 20/27 (74%) | [ops-coverage.md](mars/reports/ops-coverage.md) |

Regression suites: e2e `32/32 PASS`, backward `32/32 PASS`, `flash_attn_combine` max|diff| `0.0` vs manual reference.

**Performance — FlashAttention-3 comparison** (Mars GPU, fp16, upstream grid: head_dim 64/128, hidden=2048, seqlen 512–16384, batch=16384/seqlen, causal on/off — 24 shapes; warmup 3 + median of 10):

Compared objects:
- **FA3-Mars (this repo)** — current `main` (`v3.1.0`): our FA3 public API over SDK HCFLASH native kernels.
- **FA3 native (vendor binary)** — vendor prebuilt `flash_attn_3_cuda` binary (reference baseline, not a dependency).
- **FA3 API (FA2-routed, self-built)** — our FA3 public API adapter routed to self-compiled FA2 kernels (tag `v3.0.0` line).
- **FA2 native** — vendor prebuilt FlashAttention-2 wheel (external reference baseline).

| Implementation | Peak TFLOPS | Mean TFLOPS (24 shapes) | Mean d=64 TFLOPS | Mean d=128 TFLOPS |
|---|---|---|---|---|
| **FA3-Mars (this repo)** | **136.9** | **96.8** | 83.9 | **109.7** |
| FA3 API (FA2-routed, self-built) | 135.9 | **100.3** | 90.7 | **110.0** |
| FA2 native (vendor wheel, reference) | 136.5 | **100.7** | 91.5 | **110.0** |
| FA3 native (vendor binary) | 131.5 | 78.3 | 60.5 | 96.1 |

What to take away:
1. **Both FA3 API routes beat the vendor FA3 native binary**: FA3-Mars (this repo) averages **1.31×** vendor native (peak 136.9 vs 131.5), and the self-compiled FA3 API (FA2-routed) averages **1.38×** vendor native.
2. **d=128 is FA3-Mars's strong zone**: mean **109.7 TFLOPS** vs **96.1** for the vendor FA3 binary (+14%), with large gains on causal shapes (S1024: 75.4 vs 49.4; S16384: 135.9 vs 111.1). On d=64 small sequences, the FA2-routed / native FA2 baselines are faster (d=64 mean ~91 vs 83.9).
3. **Fully self-compiled option**: `FA3 API (FA2-routed, self-built)` (tag `v3.0.0`) uses our FA3 Python API on self-compiled FlashAttention-2 kernels (zero vendor binaries), matches FA2 native closely, and beats the vendor FA3 binary on average (1.38× mean). It is forward-only (mirrors the reference contract on that line), whereas `main` adds real backward and `flash_attn_combine` on top of HCFLASH.

Full 24-shape table and data: [FA3_FAMILY_COMPARISON.md](mars/reports/FA3_FAMILY_COMPARISON.md). Version-to-version history: [VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md).

![FA3 family forward speed vs sequence length](mars/reports/charts/fa3_family_vs_seqlen.svg)

![FA3 family peaks and means](mars/reports/charts/fa3_family_peak_mean.svg)

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify flash-attn-3-mars on a Mars HTHPCC machine. Run steps in order, report each result, and stop on failure:
1. Check the environment: Mars GPU idle (`ht-smi`), HTHPCC SDK present with HCFLASH (`ls /opt/hpcc/lib/libhcFlashAttn.so`), and a Python environment with the Mars build of torch (`python -c "import torch; print(torch.cuda.is_available())"`).
2. Get the source: git clone https://github.com/mzyuan-metax/flash-attn-3-mars.git && cd flash-attn-3-mars
3. Build the pure-Python wheel: python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/ (deps can be installed with bash mars/scripts/install_deps.sh if needed).
4. Install: python -m pip install --no-index dist/flash_attn_3-*.whl
5. Verify and run the demo (with LD_LIBRARY_PATH including /opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib):
   python mars/tests/fa3_e2e.py (expect 32/32 PASS),
   python mars/tests/fa3_backward.py (expect 32/32 PASS),
   and python mars/samples/dense-fwd-bwd/run.py (expect PASS).
```

## 5. Build

```bash
bash mars/scripts/install_deps.sh
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python -m pip install --no-index dist/flash_attn_3-*.whl
```

> Pure Python build (no compiler required). Details, environment bridging and version overrides: [mars/QUICK_START.md](mars/QUICK_START.md); dependencies: [mars/requirements.txt](mars/requirements.txt).

## 6. Verification

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
python mars/tests/fa3_e2e.py
python mars/tests/fa3_backward.py
python mars/tests/fa3_error_parity.py
python mars/samples/dense-fwd-bwd/run.py
```

> Test conditions and per-item data: [AGENTS.md](AGENTS.md) §4, [mars/QUICK_START.md](mars/QUICK_START.md), and lists in [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
python mars/samples/dense-fwd-bwd/run.py
# Or a quick inline check:
python - <<'EOF'
import torch
from flash_attn_3 import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True)
print(out.shape, lse.shape)   # torch.Size([1, 128, 8, 64]) torch.Size([1, 8, 128])
EOF
```

> Demo cases: [mars/samples/README.md](mars/samples/README.md); FA3-family benchmark script: `python mars/benchmarks/bench_fa3_family.py --impl fa3_mars --out out.jsonl` (see [mars/QUICK_START.md](mars/QUICK_START.md)).

## 8. Requirements

**Hardware**: Mars GPU (requires the HCFLASH component of HTHPCC SDK).

**Software threshold**: `HTHPCC SDK ≥ 3.10.2.6` (minimum version constraint; exact build version in [AGENTS.md](AGENTS.md)); Linux; Python ≥ 3.8.

**Key dependencies** (exact pinned versions in [mars/requirements.txt](mars/requirements.txt); installer script `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13 (Mars HTHPCC build) | Tensor and runtime (`torch.cuda` maps to `hc_runtime`) |
| einops | ≥0.7 | Tensor reshaping |
| packaging / ninja | — | Packaging / build helpers |
| HCFLASH (`libhcFlashAttn.so`) | With HTHPCC SDK | Native attention kernel library (out-of-band SDK component, not via pip) |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | Related repository: FA2 kernels (backend of the v3.0.0 self-compiled API line) |

## 9. Releases

Releases are tagged `v3.0.0`, `v3.0.0-hcflash` and `v3.1.0`, each with a prebuilt pure-Python wheel attached: see the [Releases](../../releases) page. Version-by-version performance comparison: [mars/reports/VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md).
License and citation: [LICENSE](LICENSE) (BSD-3-Clause). Public API design based on FlashAttention-3 (Copyright (c) 2023, Tri Dao); please cite the original FlashAttention work if you use this package in research.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
