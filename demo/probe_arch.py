#!/usr/bin/env python3
"""probe_arch — architecture inventory for ExpertStream porting.

Reads ONLY config.json + model.safetensors.index.json (no model load, works
even on a partial download). For each model it prints: arch, quant,
layers/experts/top-k, expert tensor naming, estimated per-expert size and
routed bytes/token (streaming physics).

Usage: python demo/probe_arch.py models/<dir> [models/<dir> ...]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def probe(mdir: Path):
    cfg_p = mdir / "config.json"
    idx_p = mdir / "model.safetensors.index.json"
    print(f"\n=== {mdir.name} ===")
    if not cfg_p.exists():
        print("  config.json MISSING (download not there yet)")
        return
    cfg = json.loads(cfg_p.read_text())
    arch = cfg.get("model_type", "?")
    n_layers = cfg.get("num_hidden_layers", "?")
    n_exp = (cfg.get("num_experts")
             or cfg.get("num_local_experts")
             or cfg.get("n_routed_experts", "?"))
    top_k = (cfg.get("num_experts_per_tok")
             or cfg.get("moe_top_k", "?"))
    quant = cfg.get("quantization", {})
    print(f"  arch={arch} layers={n_layers} experts={n_exp} top_k={top_k}")
    print(f"  quant: bits={quant.get('bits', '?')} group={quant.get('group_size', '?')} "
          f"mode={quant.get('mode', 'affine')}")
    hid = cfg.get("hidden_size", "?")
    moe_dim = (cfg.get("moe_intermediate_size")
               or cfg.get("intermediate_size", "?"))
    print(f"  hidden={hid} moe_intermediate={moe_dim}")

    if not idx_p.exists():
        print("  index.json MISSING -- retry when the download is further along")
        return
    idx = json.loads(idx_p.read_text())
    wm = idx["weight_map"]

    # expert tensor pattern: group by suffix after layers.N.
    pat = re.compile(r"model\.layers\.\d+\.(.+)")
    suffixes = defaultdict(int)
    for name in wm:
        m = pat.match(name)
        if m:
            suffixes[m.group(1)] += 1
    exp_like = {s: c for s, c in suffixes.items()
                if re.search(r"expert|switch_mlp|moe", s, re.I)}
    print(f"  per-layer tensors: {len(suffixes)} suffixes; expert-like:")
    for s, c in sorted(exp_like.items()):
        print(f"    {s}  (x{c})")
    if not exp_like:
        print("    NONE -- unexpected naming, needs manual inspection")

    # physics: bytes per expert and per token (only if the numbers are present)
    try:
        bits = float(quant.get("bits", 4))
        per_exp = 3 * int(hid) * int(moe_dim) * bits / 8  # gate+up+down
        n_moe_layers = int(n_layers)  # upper bound (some layers are dense)
        per_tok = per_exp * int(top_k) * n_moe_layers
        pool = per_exp * int(n_exp) * n_moe_layers
        print(f"  ~{per_exp/1e6:.1f} MB/expert | routed cold ~{per_tok/1e9:.2f} GB/token "
              f"| expert pool ~{pool/1e9:.0f} GB (upper bound, dense layers included)")
    except (TypeError, ValueError):
        print("  physics: missing fields, calculation skipped")


if __name__ == "__main__":
    targets = [Path(a) for a in sys.argv[1:]] or sorted(
        p for p in Path("models").iterdir() if p.is_dir() and not p.name.startswith("."))
    for t in targets:
        probe(t)
