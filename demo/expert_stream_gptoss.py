#!/usr/bin/env python3
"""ExpertStream v1 adapter -> gpt_oss (GPT-OSS-120B, MXFP4).

Differences vs qwen3_next/qwen3_moe are handled here, without touching the
core engine (m1/m2):
  1. on-disk naming: mlp.experts.{gate,up,down}_proj.{weight,scales,bias}
     (NOT switch_mlp; the part is "bias" singular, NOT "biases" -- MXFP4 has
     no zero-point, so this bias is the additive FFN bias).
  2. block class: MLPBlock, with .router (not .gate) and .experts (SwitchGLU).
  3. forward: router -> mlx_topk -> softmax over the top-k -> experts(x, inds);
     no norm_topk_prob, no shared expert.
  4. MXFP4: gather_qmm on remapped slots is already bit-identical (exactness
     gate in demo/test_mxfp4_gather.py, PASS on mlx 0.31.2 and 0.32.0).

NOTE: this reconfigures the slab_index/expert_stream_v1 globals (naming+PARTS)
for gpt_oss and does NOT restore them: one process = one model. Do not import
this adapter in the same process that streams a qwen model.
"""
import sys
import time
from pathlib import Path

_M1 = Path(__file__).resolve().parent.parent / "m1"
_M2 = Path(__file__).resolve().parent.parent / "m2"
for p in (str(_M1), str(_M2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import re  # noqa: E402
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import mlx_lm.models.gpt_oss as gpo  # noqa: E402
import slab_index as si  # noqa: E402
import expert_stream_v1 as v1  # noqa: E402

# --- global reconfiguration for gpt_oss naming/quant (persistent) -----------
_GPTOSS_PARTS = ("weight", "scales", "bias")
si._NAME_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.experts\."
    r"(gate_proj|up_proj|down_proj)\.(weight|scales|bias)$")
si.PARTS = _GPTOSS_PARTS
v1.PARTS = _GPTOSS_PARTS

_ORIG_MLP_CALL = gpo.MLPBlock.__call__
_mlx_topk = gpo.mlx_topk
_PATCHED = False


def _mlp_dispatch(self, x):
    ent = v1._BLOCK_REGISTRY.get(id(self))
    if ent is None:
        return _ORIG_MLP_CALL(self, x)
    es, st = ent
    return es._sync_moe(st, self, x)


def _patch_mlp():
    global _PATCHED
    if not _PATCHED:
        gpo.MLPBlock.__call__ = _mlp_dispatch
        _PATCHED = True


class ExpertStreamGptOss(v1.ExpertStreamV1):
    def _sync_moe(self, st, block, x):
        if self.full:
            return _ORIG_MLP_CALL(block, x)
        # replicate MLPBlock.__call__ with slot-remapped indices
        g = block.router(x)
        experts, inds = _mlx_topk(g, k=self.top_k, axis=-1)
        expert_weights = mx.softmax(experts, axis=-1, precise=True)

        t0 = time.perf_counter()
        mx.eval(inds)
        inds_np = np.array(inds)
        self.c["sync_s"] += time.perf_counter() - t0
        self.c["moe_calls"] += 1
        rows = inds_np.reshape(-1, inds_np.shape[-1])
        decode = rows.shape[0] == 1
        if decode:
            self.c["d_syncs"] += 1
            if st.layer_pos == 0:
                self.c["d_tokens"] += 1

        chunks = self._plan_chunks(rows)
        if len(chunks) == 1:
            self._ensure(st, rows, decode)
            slot_inds = st.lut[inds_np].astype(np.uint32)
            y = block.switch_mlp(x, mx.array(slot_inds))
        else:
            assert inds_np.shape[0] == 1, "chunked prefill assumes batch 1"
            parts = []
            for s, e in chunks:
                self._ensure(st, rows[s:e], False)
                slot_inds = st.lut[rows[s:e]][None].astype(np.uint32)
                parts.append(block.switch_mlp(x[:, s:e], mx.array(slot_inds)))
            y = mx.concatenate(parts, axis=1)
        y = y * mx.expand_dims(expert_weights, axis=-1)
        y = y.sum(axis=-2)
        if decode and not v1.NO_ASYNC:
            mx.async_eval(y)
        return y


def install_120b(model, model_ref: str, cache_gb=30, verbose=True):
    class _Shim:
        Qwen3NextSparseMoeBlock = gpo.MLPBlock
    for layer in model.layers:
        blk = getattr(layer, "mlp", None)
        if isinstance(blk, gpo.MLPBlock):
            # aliases expected by v1.__init__ and its install loop
            blk.switch_mlp = blk.experts
            blk.num_experts = blk.num_local_experts
            blk.top_k = blk.num_experts_per_tok
            if not hasattr(blk, "sharding_group"):
                blk.sharding_group = None
    v1_q3n, v1_pb, v1_pl = v1.q3n, v1._patch_block_class, v1._patch_layer_class
    v1.q3n = _Shim
    v1._patch_block_class = _patch_mlp
    v1._patch_layer_class = lambda cls: None
    try:
        es = ExpertStreamGptOss(
            model, model_ref, cache_gb=cache_gb, lane="sync",
            prefetch="off", policy="legacy", verbose=verbose)
    finally:
        v1.q3n, v1._patch_block_class, v1._patch_layer_class = v1_q3n, v1_pb, v1_pl
    return es
