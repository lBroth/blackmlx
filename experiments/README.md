# A2 coalesced-expert offload (experiment)

An expert reader for the ExpertStream engine that fetches each cold expert as
**one contiguous block** from a coalesced side-file, instead of nine scattered
`pread`s from the model shards. Same bytes, same output, fewer syscalls.

## Credit

The coalescing idea and the side-file format are [@doramirdor](https://github.com/doramirdor)'s
(mbolt), from [ml-explore/mlx-lm#1438](https://github.com/ml-explore/mlx-lm/issues/1438).
The side-file is produced by his `coalesce_rewrite.py`
([gist](https://gist.github.com/doramirdor/0aeb975a99eb5a4644a3d105b57e3909)),
which lays out each expert's nine sub-tensors (gate/up/down x weight/scales/biases)
contiguously and writes a manifest with per-expert offsets. This directory only
adds the reader that consumes that file inside our engine, plus the A/B harness.

## What it measures

The engine fetches at the MoE-block dispatch, so it already knows the whole set
of selected experts for a layer before it reads. One read per expert serving all
three projections is the natural shape here, not an extra cache over per-module
LRUs, so this is genuine A2 rather than a per-projection workaround.

Only two things change from the stock reader: the byte source (side-file vs
shards) and the read count (9 preads per cold expert to 1). dtype and shape come
from the same `SlabIndex` the stock path uses, so the arrays are byte-identical.

## Result

Qwen3-235B-A22B-Instruct-2507-4bit, resident 25/128 experts per layer
(~fraction 0.2, table ~2.6x the 48GB RAM), greedy, warmup then three repeats,
each arm in its own process, on an M5 Pro:

| | stock | A2 | |
|---|---|---|---|
| steady decode | 2.477 +/- 0.002 tok/s | 3.249 +/- 0.002 tok/s | +31.2% |
| time to first token | 10.83 s | 10.03 s | -7.4% |
| SSD bytes read | 174.6 GiB | 174.6 GiB | unchanged |
| generated text | | | identical |

Arms swapped gives +31.3%, and stock reads 2.477 first vs 2.478 last, so
position does not matter (both files dwarf RAM). The gain is IOPS and latency,
not bandwidth: the side-file has zero alignment padding here, so A2 reads the
exact same bytes in one seek instead of nine.

**Why it lands at +31% and not the ~+43% the slice-size law predicts for this
geometry:** the stock reader here is already coalesced-per-part (one merged
pread per part across a run of consecutive experts), so part of the A2 gain is
already banked by the baseline. The effective per-expert I/O gain is ~1.33, not
the ~1.45 a fully scattered baseline would give. The size of the A2 win depends
on how coalesced the baseline it is measured against already is.

## Reproduce

```sh
# 1. build the side-file with doramirdor's tool (one offline pass, bit-exact verified)
python coalesce_rewrite.py --model <model_dir> --out experts_coalesced.bin

# 2. A/B stock vs A2, one arm per process
python experiments/run_a2_bench.py <model_dir> --layout stock --cache-gb 24
python experiments/run_a2_bench.py <model_dir> --layout a2 \
    --sidefile experts_coalesced.bin --cache-gb 24
```

The side-file is a disposable derived cache (source-stamped in its manifest);
reading straight from the shards stays the always-correct fallback.
