# flash-attn-3-mars

[中文版](README_CN.md)

## 1. Overview

`flash_attn_3` implements the FlashAttention-3 public API on the Mars HTHPCC (hpcc) stack:

1. **Backend**: the HCFLASH native attention kernel library (`libhcFlashAttn.so`), an official HTHPCC SDK component with native Mars GPU kernels and a torch-independent `extern "C"` API.

2. **Form**: a pure-Python package bound to the kernel library through `ctypes` — no compiled extension of its own, and no vendor prebuilt binary bundled or required.

3. **Contract**: upstream signatures, keyword names and behavior contracts are preserved; native backward and `flash_attn_combine` are added, making this package a superset of the forward-only reference build on this platform.

> Upstream API design reference: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause).

### Version

| Branch / tag | Version | Status | Notes |
|---|---|---|---|
| `main` | 3.1.0 | Current line | Tag `v3.1.0-optimized` plus doc/test commits; HCFLASH backend + combine + backward + shape-based dual-backend routing |
| tag `v3.1.0-optimized` | 3.1.0 | Latest release | Shape-based routing: regular dense/varlen shapes run on self-compiled FA2 forward kernels; long sequences and all backward stay on HCFLASH |
| tag `v3.1.0` | 3.1.0 | Supported | HCFLASH native kernel backend + `flash_attn_combine` + backward (superset of reference build) |
| tag `v3.0.0-hcflash` | 3.0.0 | Supported (historical) | HCFLASH native kernel backend without `flash_attn_combine` |
| tag `v3.0.0` | 3.0.0 | Archive | Historical line: FA3 API adapter routed to FlashAttention-2 kernels (kept for self-compiled backends) |

> Release identifiers (including the SDK version) live in [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only and this README carries no SDK version number.

## 2. Features

**Supported**:

1. All 6 public functions with signatures, keyword names, defaults and docstrings aligned to the reference contract; shape-based routing to HCFLASH C API (`mha_fwd`, `mha_varlen_fwd`, `mha_fwd_kvcache`).

2. Dense and varlen forward: MQA/GQA, causal (bottom-right aligned), sliding window, softcap (`tanh`-cap semantics), `return_attn_probs` → `(out, lse)`, qkvpacked (5d and 4d GQA-packed), varlen `seqused_k` and `cu_seqlens_q != cu_seqlens_k`.

3. `flash_attn_with_kvcache`: paged KV (`page_table`), `cache_batch_idx`, interleaved/non-interleaved rotary, in-place k/v append into cache, split-KV (`num_splits` 1..128 or 0 heuristic, real fp32 accumulators), `return_softmax_lse` 4-tuple.

4. **Backward propagation** (dense / varlen / qkvpacked, fp16/bf16, causal, GQA, softcap, deterministic) via `mha_bwd` / `mha_varlen_bwd` — a superset of the vendor reference build on this platform, which is forward-only.

5. `flash_attn_combine` (`out_partial` / `lse_partial` split merge, pure torch, upstream semantics) — also a superset.

6. Error-contract parity for unsupported inputs (fp8 gate, `qv` gate, rotary without k/v, cache_seqlens dtype, unsupported-entry `NotImplementedError` messages).

7. Scheduling-hint parameters (`attention_chunk`, dense/varlen `num_splits`, `pack_gqa`, `sm_margin`, `scheduler_metadata`) are accepted and ignored.

**Unsupported / known limitations** (full lists and reasons in [api-coverage.md](mars/reports/api-coverage.md) and [ops-coverage.md](mars/reports/ops-coverage.md)):

1. FP8 inputs are not supported on any architecture (HCFLASH kernels support fp16/bf16 only); fp32 attention is not supported.

2. `qv` (`head_size_v != 512` rejected; `== 512` unimplemented), varlen `seqused_q`, and `get_scheduler_metadata` (no C API entry point).

3. Varlen-decode inputs of `with_kvcache` (`cu_seqlens_q` / `cu_seqlens_k_new` / `rotary_seqlens`) and `cache_leftpad` (dead parameter in the C API) are explicitly rejected.

4. Head dimensions: forward ≤ 512, backward ≤ 256, multiples of 8 (internally rounded up to 32).

5. `num_splits` on dense/varlen is a scheduling no-op (C API uses 1 internally; kvcache `num_splits` is honored).

## 3. Functionality

Core capabilities:

1. Training (fwd + bwd) and inference (kvcache decode / paged KV / split-KV) attention via the FA3 public API.

2. Drop-in compatibility with code written against `flash_attn_3` on Mars, including explicit, safe errors where the backend cannot honor a parameter.

3. Pure-Python `py3-none-any` wheel; kernels come from the SDK's HCFLASH library at runtime (lazy-loaded via `ctypes`).

4. Shape-based dual-backend routing on `main`: regular dense/varlen shapes run on self-compiled FA2 forward kernels; long sequences and all backward passes stay on HCFLASH; `FA3_ROUTE_D64_FA2=0` falls back to pure HCFLASH.

5. Alternative self-compiled kernel backend via the `v3.0.0` tag (FA3 API adapter over self-compiled FA2 kernels, zero vendor binaries).

**Test coverage** (only categories applicable to this operator library are listed; per-item data in [AGENTS.md](AGENTS.md) §4–§5 and [ops/REPORT.md](mars/ops/REPORT.md)):

| Category | Coverage | List |
|---|---|---|
| Function APIs | 5/6 (83%) | [api-coverage.md](mars/reports/api-coverage.md) |
| Operators | 20/27 (74%) | [ops-coverage.md](mars/reports/ops-coverage.md) |

Regression suites (one-click runner: `bash mars/tests/run_all.sh`): e2e `32/32 PASS`, backward `32/32 PASS`, `flash_attn_combine` max|diff| `0.0` vs manual reference.

**Performance — FlashAttention-3 family comparison** (Mars GPU, fp16, upstream grid: head_dim 64/128, hidden=2048, seqlen 512–16384, batch=16384/seqlen, causal on/off — 24 shapes; warmup 3 + median of 10; two interleaved rounds):

Compared objects:

1. **`fa3-301` (this repo)** — current `main`: our FA3 public API over SDK HCFLASH native kernels, with regular dense shapes routed to self-compiled FA2 forward kernels (`FA3_ROUTE_D64_FA2=0` falls back to pure HCFLASH); backward always on HCFLASH.

2. **`fa2-283` (FA2 Mars development version)** — the tuned mainline of the companion repository [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) (host dispatch/grid tuning + launch guards).

3. **FA2 native** — vendor prebuilt FlashAttention-2 wheel (external reference baseline).

4. **FA3 native** — vendor prebuilt FlashAttention-3 binary (reference baseline, not a dependency).

| Implementation | Definition | Peak TFLOPS | Mean (24 shapes) | Mean d=64 | Mean d=128 |
|---|---|---|---|---|---|
| **`fa3-301` (this repo)** | FA3 API, HCFLASH + shape-based dual-backend routing | **139.0** | **96.6** | **87.9** | **105.3** |
| `fa2-283` (FA2 Mars development version) | FA2 2.8.3 line, host dispatch/grid tuning | 136.3 | 97.2 | 89.4 | 105.1 |
| FA2 native (vendor wheel) | Vendor prebuilt FA2 | **141.8** | 97.9 | 83.8 | 111.9 |
| FA3 native (vendor binary) | Vendor prebuilt FA3 | 131.5 | 77.7 | 59.3 | 96.1 |

What to take away:

1. **`fa3-301` (this repo) leads the vendor FA3 binary decisively**: two-round interleaved mean ratio **1.268× / 1.415×**, with the largest advantage at d=64 (+30 TFLOPS or more); the vendor FA3 binary has no host tuning/scheduler layer and regresses severely at d=64 — the weakest of the four.

2. **On par with `fa2-283` and FA2 native**: shape-based dual-backend routing (d=64 all sequences + d=128 S≤4096 to self-compiled FA2 forward; d=128 S≥8192 and backward kept on HCFLASH) lifts the d=64 mean by +17% and d=128 causal S1024 from 75 to 101 TFLOPS; essentially level with `fa2-283` (0.989× / 0.998× in the earlier three-way rounds) and consistently about 5% ahead of FA2 native.

3. **Superset capabilities retained**: native backward, `flash_attn_combine` and kvcache split-KV; `FA3_ROUTE_D64_FA2=0` provides a one-key fallback to pure HCFLASH.

Full 24-shape table, archive and raw data: [FA3_OPTIMIZATION_ARCHIVE.md](mars/reports/FA3_OPTIMIZATION_ARCHIVE.md), [FA3_FAMILY_COMPARISON.md](mars/reports/FA3_FAMILY_COMPARISON.md). Version-to-version history: [VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md).

![fa3-301 vs fa2-283 vs FA2/FA3 native](mars/reports/charts/fa3_301_fourway.svg)

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify flash-attn-3-mars on a Mars HTHPCC machine. Run steps in order, report each result, and stop on failure:
1. Check the environment: Mars GPU idle (`ht-smi`), HTHPCC SDK present with HCFLASH (`ls /opt/hpcc/lib/libhcFlashAttn.so`), and a Python environment with the Mars build of torch (`python -c "import torch; print(torch.cuda.is_available())"`).
2. Get the source: git clone https://github.com/mzyuan-metax/flash-attn-3-mars.git && cd flash-attn-3-mars
3. Build the pure-Python wheel: python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/ (deps can be installed with bash mars/scripts/install_deps.sh if needed).
4. Install: python -m pip install --no-index dist/flash_attn_3-*.whl
5. Verify and run the demo (with LD_LIBRARY_PATH including /opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib):
   bash mars/tests/run_all.sh (one-click runner; expect ALL PASS),
   or individually: python mars/tests/fa3_e2e.py (expect 32/32 PASS),
   python mars/tests/fa3_backward.py (expect 32/32 PASS),
   python mars/samples/dense-fwd-bwd/run.py (expect PASS).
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
bash mars/tests/run_all.sh          # one-click runner (single-GPU queue + repo self-check)
# Or run individually:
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
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | Related repository: FA2 kernels (backend of the `v3.0.0` self-compiled API line and of `main` shape-based routing) |

## 9. Releases

1. Releases are tagged `v3.0.0`, `v3.0.0-hcflash`, `v3.1.0` and `v3.1.0-optimized` (latest), each with a prebuilt pure-Python wheel attached: see the [Releases](../../releases) page.

2. Version-by-version performance comparison: [VERSIONS_PERFORMANCE.md](mars/reports/VERSIONS_PERFORMANCE.md); four-way comparison archive: [FA3_OPTIMIZATION_ARCHIVE.md](mars/reports/FA3_OPTIMIZATION_ARCHIVE.md).

3. License and citation: [LICENSE](LICENSE) (BSD-3-Clause). Public API design based on FlashAttention-3 (Copyright (c) 2023, Tri Dao); please cite the original FlashAttention work if you use this package in research.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
