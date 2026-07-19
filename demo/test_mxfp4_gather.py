#!/usr/bin/env python3
"""test_mxfp4_gather — exactness gate for gpt_oss: gather_qmm with mode=mxfp4
on a remapped slot table must be BIT-IDENTICAL to the gather on the full table.

Loads only layer 0's expert tensors from the real safetensors (no full model
load). PASS means the streamed slot-remap path is exact for MXFP4.
"""
import inspect
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

# Model dir: BLACKMLX_MODEL env, argv[1], or the repo's models/ default.
_DEFAULT = Path(__file__).resolve().parents[1] / "models" / "gpt-oss-120b-mxfp4-q4"
MODEL = Path(os.environ.get("BLACKMLX_MODEL", sys.argv[1] if len(sys.argv) > 1 else _DEFAULT))
if not (MODEL / "model.safetensors.index.json").exists():
    sys.exit(f"model not found at {MODEL} — set BLACKMLX_MODEL or pass a path as argv[1] "
             "(an MXFP4 gpt_oss checkpoint, e.g. mlx-community/gpt-oss-120b-MXFP4-Q4)")

idx = json.loads((MODEL / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]
pref = "model.layers.0.mlp.experts.gate_proj"
shard = wm[f"{pref}.weight"]
assert wm[f"{pref}.scales"] == shard, "weight and scales in different shards"

print(f"shard: {shard}")
tensors = mx.load(str(MODEL / shard))
w = tensors[f"{pref}.weight"]
s = tensors[f"{pref}.scales"]
print(f"weight {w.shape} {w.dtype} | scales {s.shape} {s.dtype}")

cfg = json.loads((MODEL / "config.json").read_text())
q = cfg["quantization"]
gs, bits = q["group_size"], q["bits"]
mode = q.get("mode", "affine")
print(f"quant: bits={bits} group={gs} mode={mode}")

mx.random.seed(7)
x = mx.random.normal((1, 4, cfg["hidden_size"])).astype(mx.bfloat16)
picked = [3, 17, 42, 99]  # sparse experts, top-4 style

# nanobind exposes (*args, **kwargs): the only real test is to call it
kw = dict(transpose=True, group_size=gs, bits=bits, mode=mode)

# reference: full table, original indices
ref = mx.gather_qmm(x, w, s, None, rhs_indices=mx.array(picked), **kw)
# slots: compacted sub-table (like the ExpertStream slots), remapped indices
w_slots = mx.contiguous(w[mx.array(picked)])
s_slots = mx.contiguous(s[mx.array(picked)])
out = mx.gather_qmm(x, w_slots, s_slots, None,
                    rhs_indices=mx.array([0, 1, 2, 3]), **kw)
mx.eval(ref, out)

a = np.array(ref.astype(mx.float32), copy=False)
b = np.array(out.astype(mx.float32), copy=False)
if a.tobytes() == b.tobytes():
    print("PASS: bit-identical on remapped slots (mxfp4)")
else:
    diff = np.abs(a - b)
    print(f"FAIL: max diff {diff.max()} over {int((diff > 0).sum())} elements")
    sys.exit(1)
