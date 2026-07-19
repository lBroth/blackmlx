#!/usr/bin/env python3
"""ExpertStream v1 adapter -> qwen3_moe (Qwen3-235B-A22B).

Differences vs qwen3_next are handled here, WITHOUT touching
m2/expert_stream_v1.py:
  1. block class: Qwen3MoeSparseMoeBlock (same forward, NO shared expert).
  2. with prefetch off, decode and prefill both go through the block dispatch
     (the exact v0 path). With prefetch on, the DecoderLayer is patched to
     build the d2 predictor side-branch (standard attention body, no is_linear
     hybrid like qwen3_next). Exactness identical either way.
  3. policy tuner: no file exists for 235B -> legacy predictor.

Usage:
    from expert_stream_qwen3moe import install_235b
    es = install_235b(model, model_dir, cache_gb=26)          # exact, no prefetch
    es = install_235b(model, model_dir, cache_gb=26, prefetch="on")
"""
import sys
from pathlib import Path

_M1 = Path(__file__).resolve().parent.parent / "m1"
_M2 = Path(__file__).resolve().parent.parent / "m2"
for p in (str(_M1), str(_M2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import time  # noqa: E402
import mlx_lm.models.qwen3_moe as q3m  # noqa: E402
import expert_stream_v1 as v1  # noqa: E402

_ORIG_Q3M_CALL = q3m.Qwen3MoeSparseMoeBlock.__call__
_ORIG_Q3M_LAYER = q3m.Qwen3MoeDecoderLayer.__call__
_PATCHED = False
_LAYER_PATCHED = False


def _q3m_dispatch(self, x):
    ent = v1._BLOCK_REGISTRY.get(id(self))
    if ent is None:
        return _ORIG_Q3M_CALL(self, x)
    es, st = ent
    return es._sync_moe(st, self, x)


def _patch_q3m():
    global _PATCHED
    if not _PATCHED:
        q3m.Qwen3MoeSparseMoeBlock.__call__ = _q3m_dispatch
        _PATCHED = True


def _q3m_layer_dispatch(self, x, mask=None, cache=None):
    ent = v1._LAYER_REGISTRY.get(id(self))
    if ent is None:
        return _ORIG_Q3M_LAYER(self, x, mask, cache)
    es, st = ent
    if x.shape[1] != 1:                 # prefill: standard body (block sync)
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))
    return es._sync_pf_layer_q3m(st, self, x, mask, cache)


def _patch_q3m_layer(cls):
    global _LAYER_PATCHED
    if not _LAYER_PATCHED:
        q3m.Qwen3MoeDecoderLayer.__call__ = _q3m_layer_dispatch
        _LAYER_PATCHED = True


class ExpertStreamQwen3Moe(v1.ExpertStreamV1):
    """v1 specialized for qwen3_moe: forward with no shared expert, plus an
    optional d2 prefetch layer dispatch."""

    def _sync_moe(self, st, block, x):
        # mirrors m2 v1._sync_moe; delta: no shared_expert (qwen3_moe has none)
        if self.full:
            return _ORIG_Q3M_CALL(block, x)
        gates = block.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = block.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if block.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        pend, self._sp_pending = self._sp_pending, []
        t0 = time.perf_counter()
        if pend:
            mx.eval(inds, *[n for ent in pend for n in ent[1:] if n is not None])
        else:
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
        if self.pf_on and self.lane == "sync" and decode:
            self._pf_drain()
            self._pf_issue(pend)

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
        y = (y * scores[..., None]).sum(axis=-2)
        if decode and not v1.NO_ASYNC:
            mx.async_eval(y)
        return y

    def _sync_pf_layer_q3m(self, st, layer, x, mask, cache):
        """qwen3_moe decode layer: standard body; when prefetch is on, build
        the d2 predictor for layer L+2 (target layer's router applied to the
        current residual) as a side branch, harvested by the next sync."""
        if self.pf_on:
            tpos = st.layer_pos + 2
            if tpos < self.n_moe_layers and tpos not in self._pf_skip:
                tl = self._layers[tpos]
                logits = tl.mlp.gate(tl.post_attention_layernorm(x))
                self._sp_pending.append(self._pred_node(tpos, logits))
        r = layer.self_attn(layer.input_layernorm(x), mask, cache)
        h = x + r
        return h + layer.mlp(layer.post_attention_layernorm(h))


def install_235b(model, model_ref: str, cache_gb=26, prefetch="off",
                 verbose=True):
    # redirect v1.__init__'s arch-specific hooks without editing it:
    # block-class detection, block patch, layer patch.
    class _Shim:
        Qwen3NextSparseMoeBlock = q3m.Qwen3MoeSparseMoeBlock
    for layer in model.layers:  # v1 asserts blk.sharding_group is None
        blk = getattr(layer, "mlp", None)
        if isinstance(blk, q3m.Qwen3MoeSparseMoeBlock) and \
                not hasattr(blk, "sharding_group"):
            blk.sharding_group = None
    v1_q3n, v1_pb, v1_pl = v1.q3n, v1._patch_block_class, v1._patch_layer_class
    v1.q3n = _Shim
    v1._patch_block_class = _patch_q3m
    # prefetch needs the layer dispatch (d2 predictor side-branch); off = no-op
    v1._patch_layer_class = (lambda cls: _patch_q3m_layer(cls)) \
        if prefetch != "off" else (lambda cls: None)
    try:
        es = ExpertStreamQwen3Moe(
            model, model_ref, cache_gb=cache_gb, lane="sync",
            prefetch=prefetch, policy="legacy", verbose=verbose)
    finally:
        v1.q3n, v1._patch_block_class, v1._patch_layer_class = v1_q3n, v1_pb, v1_pl
    return es
