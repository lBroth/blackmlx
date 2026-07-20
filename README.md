# blackmlx

Run MoE models larger than your Mac's RAM, at usable speed, with exact output.

blackmlx is a streaming layer on top of [mlx-lm](https://github.com/ml-explore/mlx-lm)
for Apple Silicon. The dense trunk of the model stays resident; the MoE experts
stream from SSD on demand into a fixed set of per-layer slots managed by an LRU
cache. The expert gather on remapped slots is bit-identical to the full model by
construction, so the streamed model produces the **same tokens** as the in-RAM
one, not an approximation.

## What this is not

Read this first. blackmlx does not make a big model small, fast, or free:

- It needs a **fast SSD**. Throughput is bounded by SSD read bandwidth whenever
  the working set exceeds the cache. On a slow external drive it will crawl.
- It is **not faster than fitting the model in RAM**. If the model fits, use
  stock mlx-lm. blackmlx is for models that otherwise would not run at all.
- Speed depends on **cache coverage**. A model whose expert pool is ~1.5x your
  cache runs well; one that is 5x your cache runs slowly, because most tokens
  miss and wait on the SSD. This is physics, not a bug (see the coverage note).
- It is **one machine, one measurement discipline**. Numbers below are from a
  MacBook Pro M5 Pro, 20-core GPU, 48 GB, macOS 26.5, and are reproducible with
  `make bench`. Your hardware will differ.

## Results

All numbers are warm-cache decode throughput on the machine above, larger-than-RAM
in every row (the model does not fit in 48 GB).

| Model | Expert pool | Fits in 48 GB? | decode tok/s | Cache hit | Exactness |
|-------|-------------|----------------|--------------|-----------|-----------|
| GPT-OSS-120B MXFP4 | 61 GB | no | **25.0 ± 0.06** (5 repeats) | 95% | slot-remap bit-identical |
| Qwen3-Coder-Next-80B-A3B Q4 | 42 GB | no | ~30 (measured) | 97% | within envelope |
| Qwen3-235B-A22B Q4 | 128 GB (2.6x RAM) | no | ~2-3 (low-coverage regime) | ~80% | within envelope |

The **120B row is the reproducible headline**: run `make bench` (repeats +
standard deviation) and `make verify` (exactness). The 80B and 235B figures are
measured points; the exact harness that produced the 80B sustained figure is
not included in this repo, so treat it as measured, not reproducible-from-here.

For reference, on the same machine and same 80B model:

- stock **mlx-lm** cannot load any of these models at all (they exceed RAM);
- **llama.cpp**, best working config, reaches 12.7 tok/s (CPU-only; its hybrid
  GPU offload paths crash on these architectures in the build tested).

## Install & run

```
pip install -e .          # or: pip install mlx mlx-lm huggingface_hub
python demo/blackmlx_demo.py mlx-community/gpt-oss-120b-MXFP4-Q4 --cache-gb 30
```

The runner auto-detects the architecture (`gpt_oss`, `qwen3_moe`, `qwen3_next`),
downloads the model if needed, and streams it. `--cache-gb` is the expert cache
budget; keep the working set under the Metal wired limit (~40 GB on a 48 GB Mac).

## Why it works

MoE expert routing has strong temporal locality. Measured on real checkpoints,
an LRU cache holding a fraction of the expert pool serves the large majority of
expert uses: the 80B at 28 GB of cache sustains ~97% hit. So most tokens never
touch the SSD, and the ones that do are overlapped with compute. A trace-driven
LRU simulator (`e1/e1_cache_sim.py`) estimates the hit rate for any cache size
from a routing trace.

At high hit rate the workload is compute-bound; at low hit rate it is
SSD-bandwidth-bound. Repeated A/B measurement found that predictive prefetch and
a sync-free decode lane do not improve batch-1 decode throughput at any tested
coverage, so both were removed and blackmlx is the exact reactive path only. The
one lever that reliably raises speed is **more cache coverage**, i.e. more RAM.

## Exactness

- Subset-slot `gather_qmm` with remapped indices is bit-identical to the full
  stacked tensor, proven on real weights across affine and MXFP4 quantization
  (`demo/test_mxfp4_gather.py`, per-arch slab identity checks in the runners).
- Known limit, always disclosed: under extreme cache pressure the chunked
  prefill changes GEMM shapes, which can change floating-point reduction order
  and flip an occasional near-tie token. Exactness is claimed for the gather
  (bit-identical, checked by `make verify`), not unconditionally for every
  token of a low-bit model under heavy chunked prefill.

## Repository

- `demo/` — one-command runner and per-architecture streaming adapters.
- `bench/` — reproducible benchmark harness (`bench.py`, `make bench`) and
  `RESULTS.md`.
- `m1/`, `m2/` — the streaming engine (slab index, LRU cache, exact gather).
- `e0/`, `e1/` — hardware ground truth and the cache simulator.
- `AGENTS.md` — orientation for contributors and AI agents.

## License

Apache-2.0. See `LICENSE`.

## Methodology

Baseline before variant, sequentially, single GPU user. Repeated runs with mean
and standard deviation; cold-start reported separately from warm throughput.
Deterministic counters (misses, SSD bytes, stall, sync). No blended numbers.
The 120B decode and exactness results regenerate from `make bench` / `make
verify`; the 80B and 235B rows are measured points as noted above.
