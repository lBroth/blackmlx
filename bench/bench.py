#!/usr/bin/env python3
"""blackmlx reproducible benchmark harness.

Measures throughput on the same exact-gather streaming path that generates
real output, with repeats and standard deviation. One model per invocation.

Measures per repeat:
  - prefill throughput (tok/s)      : prompt tokens / prefill wall time
  - decode throughput (tok/s)       : generated tokens / decode wall time
  - TTFT (s)                        : time to first generated token
  - cache hit rate                  : streamed expert hits / uses
  - SSD bytes read                  : real miss traffic
  - peak GPU memory (GiB)

Reports mean +/- stddev across repeats. Writes a JSON report with --out.

Usage:
  python bench/bench.py <hf-repo-or-path> --cache-gb 30 --tokens 256 --repeats 5
  python bench/bench.py <path> --context 8000   # long-prompt / context sweep
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("demo", "m1", "m2"):
    sys.path.insert(0, str(ROOT / p))

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402


def install(arch, model, model_dir, cache_gb, prefetch="off",
            policy="frugal", lane="sync"):
    ref = str(model_dir)
    if arch == "gpt_oss":
        from expert_stream_gptoss import install_120b
        return install_120b(model, ref, cache_gb=cache_gb, verbose=False)
    if arch == "qwen3_moe":
        from expert_stream_qwen3moe import install_235b
        return install_235b(model, ref, cache_gb=cache_gb,
                            prefetch=prefetch, verbose=False)
    if arch == "qwen3_next":
        import expert_stream_v1 as v1
        return v1.ExpertStreamV1(model, ref, cache_gb=cache_gb, lane=lane,
                                 prefetch=prefetch, policy=policy, verbose=False)
    raise SystemExit(f"unsupported arch {arch!r}")


def one_run(model, tokenizer, es, ids, max_tokens):
    """Return (prefill_tps, decode_tps, ttft_s, hit, ssd_gib, peak_gib)."""
    for k in list(es.c):            # reset counters between repeats
        es.c[k] = 0
    mx.reset_peak_memory()
    n_prompt = len(ids)
    t_start = time.perf_counter()
    t_first = None
    n = 0
    last = time.perf_counter()
    for r in stream_generate(model, tokenizer, ids, max_tokens=max_tokens,
                             sampler=make_sampler(temp=0.0)):
        now = time.perf_counter()
        if t_first is None:
            t_first = now                       # first generated token emitted
            prefill_s = t_first - t_start
        n += 1
        last = now
    decode_s = last - t_first if t_first else float("nan")
    c = es.c
    hits, miss = c["d_hits"], c["d_misses"]
    return dict(
        prefill_tps=n_prompt / prefill_s,
        decode_tps=(n - 1) / decode_s if n > 1 else float("nan"),
        ttft_s=prefill_s,
        hit=100 * hits / max(1, hits + miss),
        ssd_gib=c["ssd_bytes"] / 2**30,
        peak_gib=mx.get_peak_memory() / 2**30,
    )


def agg(runs, key):
    xs = [r[key] for r in runs]
    return dict(mean=round(st.mean(xs), 2),
                std=round(st.pstdev(xs), 2) if len(xs) > 1 else 0.0,
                n=len(xs), raw=[round(x, 2) for x in xs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cache-gb", type=float, default=30)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed runs before measuring (cache warm)")
    ap.add_argument("--context", type=int, default=0,
                    help="pad the prompt to ~N tokens for a context-sweep point")
    # A/B lever knobs (qwen3_next only)
    ap.add_argument("--prefetch", default="off", choices=["auto", "on", "off"])
    ap.add_argument("--policy", default="frugal",
                    choices=["frugal", "balanced", "legacy"])
    ap.add_argument("--lane", default="sync", choices=["sync", "opt"])
    ap.add_argument("--no-async", action="store_true",
                    help="disable per-layer async_eval pipelining (A/B)")
    ap.add_argument("--label", default=None, help="tag for this A/B cell")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.no_async:
        import expert_stream_v1 as v1
        v1.NO_ASYNC = True

    from blackmlx_demo import resolve_model, detect_arch
    model_dir = resolve_model(a.model)
    arch = detect_arch(model_dir)
    model, tokenizer = load(str(model_dir), lazy=True)
    es = install(arch, model, model_dir, a.cache_gb,
                 prefetch=a.prefetch, policy=a.policy, lane=a.lane)

    base = ("Explain in depth how modern operating systems manage virtual "
            "memory, paging, and swap, with concrete examples. ")
    prompt = base
    if a.context:
        prompt = base * max(1, a.context // 20)     # crude token padding
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True)

    for _ in range(a.warmup):
        one_run(model, tokenizer, es, ids, min(64, a.tokens))

    runs = [one_run(model, tokenizer, es, ids, a.tokens)
            for _ in range(a.repeats)]

    report = {
        "model": model_dir.name, "arch": arch, "cache_gb": a.cache_gb,
        "label": a.label, "prefetch": a.prefetch, "policy": a.policy,
        "lane": a.lane, "no_async": a.no_async,
        "gen_tokens": a.tokens, "prompt_tokens": len(ids), "repeats": a.repeats,
        "decode_tps": agg(runs, "decode_tps"),
        "prefill_tps": agg(runs, "prefill_tps"),
        "ttft_s": agg(runs, "ttft_s"),
        "hit_pct": agg(runs, "hit"),
        "ssd_gib": agg(runs, "ssd_gib"),
        "peak_gib": agg(runs, "peak_gib"),
    }
    print(json.dumps(report, indent=2))
    d = report["decode_tps"]; p = report["prefill_tps"]; t = report["ttft_s"]
    print(f"\n{model_dir.name} @ cache {a.cache_gb}GB, {a.repeats} repeats:")
    print(f"  decode  {d['mean']} +/- {d['std']} tok/s")
    print(f"  prefill {p['mean']} +/- {p['std']} tok/s")
    print(f"  TTFT    {t['mean']} +/- {t['std']} s")
    print(f"  hit     {report['hit_pct']['mean']}%  "
          f"peak {report['peak_gib']['mean']} GiB")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))
        print(f"  -> {a.out}")


if __name__ == "__main__":
    main()
