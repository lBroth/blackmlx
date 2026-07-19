#!/usr/bin/env python3
"""blackmlx one-command demo: stream a larger-than-RAM MoE model from SSD
with exact (slot-remapped) gather, on Apple Silicon via mlx-lm.

Auto-detects the architecture (qwen3_next / qwen3_moe / gpt_oss) and picks
the matching ExpertStream adapter. Downloads the model from Hugging Face if
a repo id is given and not present locally.

Examples:
    # GPT-OSS-120B (63GB) on a 48GB Mac, ~25 tok/s exact:
    python demo/blackmlx_demo.py mlx-community/gpt-oss-120b-MXFP4-Q4 --cache-gb 30

    # Qwen3-235B-A22B (2.6x RAM) — the "big flex" on 48GB or a 128GB Studio:
    python demo/blackmlx_demo.py mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit --cache-gb 30

    # Prompt of your own, N tokens:
    python demo/blackmlx_demo.py <model> --prompt "Explain paging." --tokens 400
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, str(ROOT / "m1"))
sys.path.insert(0, str(ROOT / "m2"))

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402


def resolve_model(ref: str) -> Path:
    """Local path as-is; else download the HF repo into models/."""
    p = Path(ref)
    if p.exists() and (p / "config.json").exists():
        return p
    local = ROOT / "models" / ref.split("/")[-1]
    if (local / "config.json").exists():
        return local
    print(f"[blackmlx] downloading {ref} -> {local} ...")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=ref, local_dir=str(local))
    return local


def detect_arch(model_dir: Path) -> str:
    return json.loads((model_dir / "config.json").read_text())["model_type"]


def install_stream(arch, model, model_dir, cache_gb):
    ref = str(model_dir)
    if arch == "gpt_oss":
        from expert_stream_gptoss import install_120b
        return install_120b(model, ref, cache_gb=cache_gb)
    if arch == "qwen3_moe":
        from expert_stream_qwen3moe import install_235b
        return install_235b(model, ref, cache_gb=cache_gb)
    if arch == "qwen3_next":
        # native path: the core engine handles qwen3_next directly.
        # prefetch defaults off: the A/B (bench/RESULTS.md) shows it does
        # not speed up batch-1 decode; it is an SSD-wear lever, opt-in.
        import expert_stream_v1 as v1
        return v1.ExpertStreamV1(model, ref, cache_gb=cache_gb,
                                 lane="sync", prefetch="off", policy="frugal")
    raise SystemExit(f"[blackmlx] unsupported architecture: {arch!r}. "
                     "Supported: gpt_oss, qwen3_moe, qwen3_next.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="HF repo id or local path")
    ap.add_argument("--cache-gb", type=float, default=30,
                    help="expert cache budget in GiB (keep total under the "
                         "wired limit; 30 is safe on a 48GB Mac)")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--prompt", default=(
        "Write a detailed technical essay (at least 500 words) explaining how "
        "mixture-of-experts transformers route tokens and why streaming experts "
        "from SSD makes larger-than-RAM models viable on a laptop."))
    args = ap.parse_args()

    model_dir = resolve_model(args.model)
    arch = detect_arch(model_dir)
    print(f"[blackmlx] model={model_dir.name} arch={arch} cache={args.cache_gb} GiB")

    model, tokenizer = load(str(model_dir), lazy=True)
    es = install_stream(arch, model, model_dir, args.cache_gb)

    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True)

    print(f"[blackmlx] generating {args.tokens} tokens (exact, streamed)...")
    t0 = time.perf_counter(); n = 0; stamps = []
    text = ""
    for r in stream_generate(model, tokenizer, ids, max_tokens=args.tokens,
                             sampler=make_sampler(temp=0.0)):
        n += 1; stamps.append(time.perf_counter()); text = r.text
    dt = time.perf_counter() - t0
    c = es.c
    hits = c["d_hits"]; miss = c["d_misses"]
    steady = None
    if n > 80:
        half = n // 2
        steady = (n - half) / (stamps[-1] - stamps[half - 1])

    print("\n" + "=" * 60)
    print(f"  model:        {model_dir.name}  ({arch})")
    print(f"  tokens:       {n} in {dt:.1f}s")
    print(f"  speed:        {n/dt:.2f} tok/s  (incl. cold start)")
    if steady:
        print(f"  steady speed: {steady:.2f} tok/s  (second half)")
    print(f"  cache hit:    {100*hits/max(1,hits+miss):.1f}%  "
          f"({hits}/{hits+miss})")
    print(f"  SSD read:     {c['ssd_bytes']/2**30:.1f} GiB")
    print(f"  peak memory:  {mx.get_peak_memory()/2**30:.1f} GiB")
    print(f"  exactness:    slot-remapped gather (bit-identical vs full table)")
    print("=" * 60)


if __name__ == "__main__":
    main()
