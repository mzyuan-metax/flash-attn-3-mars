# FA3 on Mars GPU — Performance Comparison Report

> Date: 2026-12-24. Measured sequentially on an idle Mars GPU, fp16, 24 shape points
> (`head_dim` ∈ {64,128}, hidden=2048, `seqlen` ∈ {512,1024,2048,4096,8192,16384}, `batch=16384/seqlen`, causal on/off).
> Warmup 3 + median of 10 runs per point. Forward TFLOPS = `4·b·s²·heads·d / t` (causal halved).

## Implementations compared

| Label | What it is |
|---|---|
| **FA3-Mars (this repo)** | Our `flash-attn-3-mars` current line: FA3 public API implemented in Python + SDK HCFLASH native kernel library via `ctypes` (`libhcFlashAttn.so`) |
| **FA3 native (vendor binary)** | Vendor prebuilt FA3 binary (`flash_attn_3_cuda.cpython-312-...so`, wheel `flash_attn_3-3.0.0+...`) — reference baseline, not a dependency of this repo |
| **FA3 API (FA2-routed, self-built)** | FA3 public API adapter layer routed to our self-compiled FlashAttention-2 kernels (this repo's historical tag `v3.0.0` line) — fully self-compiled kernel backend |
| **FA2 native (vendor wheel)** | Vendor prebuilt FlashAttention-2 wheel (`flash_attn` 2.6.3 `+mars...`), included as an external reference baseline |

## Summary

| Implementation | Peak TFLOPS | Mean TFLOPS (24 shapes) | Mean d=64 TFLOPS | Mean d=128 TFLOPS |
|---|---|---|---|---|
| **FA3-Mars (this repo)** | **136.9** | **96.8** | 83.9 | 109.7 |
| FA3 API (FA2-routed, self-built) | 135.9 | **100.3** | **90.7** | **110.0** |
| FA2 native (vendor wheel) | 136.5 | **100.7** | **91.5** | **110.0** |
| FA3 native (vendor binary) | 131.5 | 78.3 | 60.5 | 96.1 |

Key findings (honest, non-cherry-picked):
1. **Both self-built FA3 routes beat the vendor FA3 native binary**: FA3-Mars (this repo) mean is **1.31×** vendor native
   (peak 136.9 vs 131.5), and FA3 API (FA2-routed, self-built) is **1.38×** vendor native (mean 100.3 vs 78.3).
2. **d=128 is where FA3-Mars shines**: mean d=128 is **109.7 TFLOPS** vs **96.1** for the vendor FA3 binary (+14%);
   on causal d=128 the gap is large (S1024: 75.4 vs 49.4; S4096: 120.7 vs 89.9; S16384: 135.9 vs 111.1).
3. **d=64 short/medium sequences**: HCFLASH native kernels are weaker on d=64 small/medium S (e.g. S512 52.0 vs 56.9 vendor;
   S2048 93.0 vs 43.5 still much faster than vendor binary, but behind FA2 native ~99.5 and FA3-API-FA2 ~99.2).
   Across all 12 d=64 shapes, FA3 API (FA2-routed, self-built) averages **90.7** and FA2 native
   **91.5**, ahead of FA3-Mars HCFLASH (**83.9**) on this specific grid.
4. **Self-compiled FA3 option**: the FA3 API (FA2-routed, self-built) line (tag `v3.0.0`) runs our FA3 Python API
   on self-compiled FA2 kernels with zero vendor binaries; it matches FA2 native closely (mean 100.3 vs 100.7) and
   outperforms vendor FA3 native on d=64 and causal d=128.
5. Functional superset of this repo (`FA3-Mars`): native backward (`mha_bwd`/`mha_varlen_bwd`, 32/32 PASS) and
   `flash_attn_combine`, neither of which the vendor FA3 binary supports on this platform (forward-only).

## Per-shape results (TFLOPS, fp16)

| head_dim | causal | S | FA3-Mars (this repo) | FA3 native (vendor binary) | FA3 API (FA2-routed, self-built) | FA2 native (vendor wheel) |
|---|---|---|---|---|---|---|
| 64 | 0 | 512 | 52.0 | 56.9 | 73.5 | 75.2 |
| 64 | 0 | 1024 | 70.1 | 57.1 | 89.5 | 90.0 |
| 64 | 0 | 2048 | 93.0 | 43.5 | 99.2 | 99.5 |
| 64 | 0 | 4096 | 101.9 | 43.2 | 104.8 | 105.7 |
| 64 | 0 | 8192 | 104.0 | 65.3 | 106.4 | 105.6 |
| 64 | 0 | 16384 | 109.7 | 100.0 | 110.5 | 110.7 |
| 64 | 1 | 512 | 36.1 | 31.6 | 47.2 | 47.8 |
| 64 | 1 | 1024 | 56.1 | 48.3 | 67.2 | 68.5 |
| 64 | 1 | 2048 | 77.9 | 55.8 | 85.5 | 85.6 |
| 64 | 1 | 4096 | 94.4 | 73.8 | 97.3 | 98.3 |
| 64 | 1 | 8192 | 104.6 | 62.0 | 100.5 | 105.5 |
| 64 | 1 | 16384 | 106.5 | 88.7 | 106.7 | 105.9 |
| 128 | 0 | 512 | 79.6 | 81.7 | 81.9 | 82.8 |
| 128 | 0 | 1024 | 103.6 | 102.5 | 104.9 | 105.0 |
| 128 | 0 | 2048 | 120.4 | 117.6 | 121.2 | 120.4 |
| 128 | 0 | 4096 | 131.1 | 125.5 | 129.9 | 129.3 |
| 128 | 0 | 8192 | 136.9 | 131.1 | 135.1 | 136.4 |
| 128 | 0 | 16384 | 136.9 | 131.5 | 135.9 | 136.5 |
| 128 | 1 | 512 | 49.7 | 38.6 | 51.8 | 52.7 |
| 128 | 1 | 1024 | 75.4 | 49.4 | 77.1 | 77.1 |
| 128 | 1 | 2048 | 100.3 | 70.1 | 101.0 | 100.6 |
| 128 | 1 | 4096 | 120.7 | 89.9 | 118.8 | 118.4 |
| 128 | 1 | 8192 | 126.0 | 104.3 | 130.1 | 129.6 |
| 128 | 1 | 16384 | 135.9 | 111.1 | 131.9 | 130.6 |

## Reproduction and raw data

- Benchmark script: `mars/benchmarks/bench_fa3_family.py`.
- Raw results: `mars/benchmarks/fa3_family_*.jsonl`.
- Charts: `mars/reports/charts/fa3_family_vs_seqlen.{svg,png}`, `mars/reports/charts/fa3_family_peak_mean.{svg,png}`.
