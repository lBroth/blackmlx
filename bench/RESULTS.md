# Results

Machine: MacBook Pro, M5 Pro, 20-core GPU, 48 GB unified memory, macOS 26.5.
All rows are larger-than-RAM (the model does not fit in 48 GB). Decode is
warm-cache throughput. Reproduce the 120B row with `make bench`; check
exactness with `make verify`.

## Throughput

| Model | Expert pool | Cache | decode tok/s | prefill tok/s | TTFT | Cache hit | Exactness |
|-------|-------------|-------|--------------|---------------|------|-----------|-----------|
| GPT-OSS-120B MXFP4 | 61 GB | 30 GB | 25.0 ± 0.06 (5 repeats) | 39.9 ± 2.5 | 2.21 s | 95% | slot-remap bit-identical |
| Qwen3-Coder-Next-80B Q4 | 42 GB | 28 GB | ~30 (measured) | — | — | 97% | within envelope |
| Qwen3-235B-A22B Q4 | 128 GB | 30 GB | ~2-3 (low coverage) | — | — | ~80% | within envelope |

The 120B row reproduces from `make bench` (repeats + stddev) and `make verify`.
The 80B and 235B rows are measured points; the harness that produced the 80B
sustained figure is not included here.

Reference on the same machine and 80B model: stock mlx-lm cannot load any of
these (they exceed RAM); llama.cpp CPU-only reaches 12.7 tok/s.

## Exactness

The streamed forward gathers experts on remapped slots. On real weights this
is bit-identical to the gather on the full stacked tensor, across affine and
MXFP4 quantization (`make verify`, plus per-arch slab identity checks in the
runners). Under extreme cache pressure a chunked-prefill GEMM shape change can
change floating-point reduction order and flip an occasional near-tie token, so
exactness is claimed for the gather, not unconditionally for every token of a
low-bit model under heavy chunked prefill.

## Cache coverage determines speed

Throughput is governed by expert-cache coverage. At high hit the workload is
compute-bound; at low hit it is SSD-bandwidth-bound. Repeated A/B measurement
(with mean and standard deviation) found that predictive prefetch and a
sync-free decode lane do not improve batch-1 decode throughput at any tested
coverage, so the engine keeps the simple exact path and prefetch defaults off.
The one lever that reliably raises speed is more cache coverage (more RAM).

## Reproduce

```
make verify                     # exactness gate (needs an MXFP4 gpt_oss model)
make bench                      # 120B decode/prefill/TTFT, 5 repeats + stddev
make ab                         # A/B the levers on the 80B (needs the model)
```

The 120B decode/prefill/TTFT figures are emitted by `bench/bench.py` with
`--repeats` and a reported standard deviation; the exactness result comes from
`make verify`. Cold-start is excluded from the warm decode figures.
