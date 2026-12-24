# benchmarks/ — 性能基准脚本与原始数据

> 在 Mars GPU 真机上运行；先设置 `LD_LIBRARY_PATH`（见 `../ENV.md`）并用 `CUDA_VISIBLE_DEVICES` 指定空闲卡。

## 脚本清单

| 脚本 | 用途 |
|---|---|
| `fa3_mars_bench.py` | 本包全网格前向基准（fp16/bf16 × d64/128 × causal 0/1 × 6 seqlen），含 fp32 SDPA 精度对拍 |
| `bench4_impls.py` | 多实现 24 点对比：`--impl fa2\|sdpa\|fa3hc\|fa3vendor\|fa3self`（`fa3hc`/`fa3vendor` 需相应 venv 中安装 `flash_attn_3`） |
| `cmp_fa2_vs_native.py` | FA2 / SDPA / FA3 24 点对比（`--impl fa2\|sdpa\|fa3`） |
| `hcflash_vs_fa2_controlled.py` | 同进程交替调用 `flash_attn`（FA2）与 `flash_attn_3`（HCFLASH）受控对拍 |
| `hcflash_vs_fa2_outliers.py` | 边界形状多轮重复对拍 |
| `cross_impl_bench.py` | 跨实现注意力对比（native/triton/tilelang/fa2/fa3 等） |

## 原始数据与报告对应

- `bench4_impls.jsonl`、`b4_fa3self.jsonl` → `../reports/FA2_FA3_5WAY_REPORT.md`（五实现对比，图表在 `../reports/charts/`）。
- `fa3_mars_parsed.json` / `fa3_mars_full.txt` → v3.0.0（FA2 路由）线全网格原始输出。
- `hcflash_bench.out` → v3.0.0-hcflash 线全网格原始输出；`bench_310.out` → v3.1.0 线全网格原始输出。
  三者对应 `../reports/VERSIONS_PERFORMANCE.md`。
- `cmp_fa2_native.jsonl`、`cmp_fa3.jsonl` → FA2 vs SDPA vs 厂商 FA3 参照（`flash-attention-mars` 报告亦用）。
- `cross_parsed.json` 与 `cross_raw/*.log` → `../reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md`。

脚本中的源码路径可用环境变量 `FA2_SRC`（flash_attn 源码目录）/`TILELANG_SRC` 指定；默认直接使用已安装包。
