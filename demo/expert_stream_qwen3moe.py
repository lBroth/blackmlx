#!/usr/bin/env python3
"""ExpertStream v1 adapter -> qwen3_moe (Qwen3-235B-A22B).

Differences vs qwen3_next are handled here, WITHOUT touching
m2/expert_stream_v1.py:
  1. block class: Qwen3MoeSparseMoeBlock (same forward, NO shared expert).
  2. decode and prefill both go through the block dispatch (the exact v0 path).

Usage:
    from expert_stream_qwen3moe import install_235b
    es = install_235b(model, model_dir, cache_gb=26)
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
_PATCHED = False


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


class ExpertStreamQwen3Moe(v1.ExpertStreamV1):
    """v1 specialized for qwen3_moe: forward with no shared expert."""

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

        t0 = time.perf_counter()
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
        y = (y * scores[..., None]).sum(axis=-2)
        if decode:
            mx.async_eval(y)
        return y


def install_235b(model, model_ref: str, cache_gb=26, verbose=True):
    # redirect v1.__init__'s arch-specific hooks without editing it:
    # block-class detection + block patch.
    class _Shim:
        Qwen3NextSparseMoeBlock = q3m.Qwen3MoeSparseMoeBlock
    for layer in model.layers:  # v1 asserts blk.sharding_group is None
        blk = getattr(layer, "mlp", None)
        if isinstance(blk, q3m.Qwen3MoeSparseMoeBlock) and \
                not hasattr(blk, "sharding_group"):
            blk.sharding_group = None
    v1_q3n, v1_pb = v1.q3n, v1._patch_block_class
    v1.q3n = _Shim
    v1._patch_block_class = _patch_q3m
    try:
        es = ExpertStreamQwen3Moe(model, model_ref, cache_gb=cache_gb,
                                  verbose=verbose)
    finally:
        v1.q3n, v1._patch_block_class = v1_q3n, v1_pb
    return es
