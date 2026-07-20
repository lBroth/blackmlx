# AGENTS.md

Guidance for AI agents and human contributors working in this repository.

## What this project is

blackmlx streams Mixture-of-Experts (MoE) expert weights from SSD on demand,
so a model whose expert pool is **larger than RAM** can run on Apple Silicon
through [mlx-lm](https://github.com/ml-explore/mlx-lm). Non-expert weights stay
resident; expert weights live on disk and are paged into a fixed set of GPU
**slots** per layer, managed by a per-layer LRU cache, reactive fetch on miss.

The defining property is **exactness**: the streamed forward pass produces
outputs bit-identical to the fully-resident model's gather, because experts are
copied into slots and the gather is re-indexed (`slot_remap`) rather than
approximated. Speed and exactness are measured on the same code path.

Reference results (M5 Pro, 48GB, measured):

| Model | Expert pool | tok/s (decode) | Cache hit | Exactness |
|-------|-------------|----------------|-----------|-----------|
| GPT-OSS-120B (MXFP4) | 61 GB | 25.0 ± 0.06 (5 repeats, warm) | 95% | slot-remap bit-identical |
| Qwen3-Coder-Next-80B (Q4) | 42 GB | ~30 (measured) | 97% | within envelope |
| Qwen3-235B-A22B (Q4) | 128 GB | ~2-3 (low-coverage regime) | ~80% | within envelope |

Numbers are warm-cache decode throughput from `bench/bench.py` (repeats +
stddev); see `bench/RESULTS.md`. Predictive prefetch and a sync-free decode lane
were measured as nulls at batch 1 and removed; the engine is the exact reactive
path only.

## Repository layout

- `m1/` — `slab_index.py`, which maps each expert's tensors to
  `(file, offset, length)` for `pread` (shared by the engine).
- `m2/` — the engine. `expert_stream_v1.py`: the exact check-before-gather
  decode path for `qwen3_next`.
- `demo/` — per-architecture adapters and the one-command runner.
- `bench/` — reproducible harness (`bench.py`) and `RESULTS.md`.
- `e0/`, `e1/` — SSD-bandwidth ground truth and a trace-driven LRU cache
  simulator that estimates hit-rate for any cache size from a routing trace.

## How to run

The one-command entry point auto-detects the model architecture and picks the
matching adapter:

```
python demo/blackmlx_demo.py <hf-repo-or-local-path> --cache-gb 30 --tokens 300
```

`--cache-gb` is the expert cache budget. Keep the total working set under the
Metal wired limit (~40 GB recommended on a 48 GB machine; going over triggers a
hard OOM crash, not a slowdown — see Invariants).

Supported architectures: `gpt_oss`, `qwen3_moe`, `qwen3_next`.

## Adding a new architecture

Each adapter is additive — it never edits `m1/` or `m2/`. To add one, mirror
`demo/expert_stream_gptoss.py`:

1. Point `slab_index._NAME_RE` and `PARTS` at the checkpoint's expert tensor
   naming (e.g. `mlp.experts.*` vs `mlp.switch_mlp.*`; note some quant formats
   use a `bias` part, others `biases`).
2. Subclass `ExpertStreamV1` and override `_sync_moe` to replicate that
   architecture's MoE block forward exactly, with expert indices remapped
   through `st.lut` to slots.
3. In the installer, alias the block attributes `ExpertStreamV1.__init__`
   expects (`switch_mlp`, `num_experts`, `top_k`, `sharding_group`).

## Invariants (do not break)

- **Exactness first.** Any change to the fetch/upload/gather path must keep the
  slot-remapped gather bit-identical to the full-table gather. Validate with
  `demo/test_mxfp4_gather.py` (or the per-arch slab identity check in the
  runners) before trusting a number.
- **Do not claim unconditional bit-exactness for low-bit models.** The gather
  is bit-identical (`make verify`), but under heavy chunked prefill a GEMM
  reduction-order change can flip an occasional near-tie token; report those
  rows as "within envelope", not "bit-exact".
- **Memory ceiling is a cliff.** Exceeding the Metal wired limit is a hard
  crash. Leave ≥2 GB headroom. The limit resets on reboot if raised via sysctl.
- **Environment is pinned.** Published numbers are tied to a specific mlx /
  mlx-lm version. Upgrade only at a deliberate release gate with full
  re-validation, never mid-measurement.
- **Validate background runs from the logs.** Long soak/bench runs are launched
  in the background; do not report a result until its log confirms completion.

## Implementation notes

- Prefill is chunked so each `switch_mlp` gather only references experts that
  fit the per-layer slot budget: `_plan_chunks` splits the batch when the
  distinct experts in a span exceed `slots_per_layer`, and the chunked path
  asserts batch size 1. This keeps the streamed gather within the resident
  slots; it is not a workaround for any specific upstream kernel bug.
