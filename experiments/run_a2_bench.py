#!/usr/bin/env python3
"""stock vs A2 coalesced offload on the ExpertStream engine, one arm per process.

stock : experts read from the model shards, 9 preads per cold expert.
a2    : experts read from the coalesced side-file, 1 pread per cold expert.

Same engine, same slots, same prompt, same greedy sampler. Correctness gate:
A2 must produce byte-identical generated text to stock, since it is the same
bytes in a different file. Only then does the speed number mean anything.
"""
import argparse
import json
import statistics as stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("m2", "m1", "demo", "experiments"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from expert_stream_qwen3moe import install_235b
import a2_offload

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--layout", choices=["stock", "a2"], required=True)
ap.add_argument("--sidefile", default=None)
ap.add_argument("--cache-gb", type=float, default=24.0)
ap.add_argument("--tokens", type=int, default=60)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--label", required=True)
ap.add_argument("--out", default=None)
a = ap.parse_args()

model, tok = load(a.model_dir, lazy=True)
es = install_235b(model, a.model_dir, cache_gb=a.cache_gb, prefetch="off", verbose=True)
print(f"[a2bench] label={a.label} layout={a.layout} "
      f"slots={es.slots_per_layer}/{es.num_experts}", flush=True)

if a.layout == "a2":
    if not a.sidefile:
        raise SystemExit("--layout a2 needs --sidefile")
    a2, _orig = a2_offload.install_a2(a.sidefile, es.idx)
    print(f"[a2bench] A2 side-file installed, block_bytes={a2.block_bytes}", flush=True)

PROMPT = ("Explain in three sentences why mixture-of-experts models can be "
          "larger than RAM yet still run.")
ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                              add_generation_prompt=True)


def one_run(max_tokens):
    for k in list(es.c):
        es.c[k] = 0
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    stamps = []
    n = 0
    text = ""
    for r in stream_generate(model, tok, ids, max_tokens=max_tokens,
                             sampler=make_sampler(temp=0.0)):
        n += 1
        stamps.append(time.perf_counter())
        text += r.text
    steady = ((n - n // 2) / (stamps[-1] - stamps[n // 2 - 1])) if n > 20 else float("nan")
    return dict(steady_tok_s=steady, ttft_s=stamps[0] - t0,
                ssd_gib=es.c["ssd_bytes"] / 2**30,
                peak_gib=mx.get_peak_memory() / 2**30, n=n), text


for i in range(a.warmup):
    one_run(min(32, a.tokens))
    print(f"[a2bench] warmup {i + 1}/{a.warmup}", flush=True)

runs = []
last = ""
for i in range(a.repeats):
    r, last = one_run(a.tokens)
    runs.append(r)
    print(f"[a2bench] repeat {i + 1}/{a.repeats}: steady {r['steady_tok_s']:.3f} tok/s "
          f"ttft {r['ttft_s']:.2f}s ssd {r['ssd_gib']:.1f}GiB", flush=True)


def agg(k):
    xs = [r[k] for r in runs]
    return dict(mean=round(stat.mean(xs), 3),
                std=round(stat.pstdev(xs), 3) if len(xs) > 1 else 0.0,
                raw=[round(x, 3) for x in xs])


out = {"label": a.label, "layout": a.layout, "cache_gb": a.cache_gb,
       "slots": es.slots_per_layer, "num_experts": es.num_experts,
       "tokens": a.tokens, "repeats": a.repeats,
       **{k: agg(k) for k in ("steady_tok_s", "ttft_s", "ssd_gib", "peak_gib")},
       "sample_output": last[:200]}
print(json.dumps(out, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"[a2bench] wrote {a.out}", flush=True)
