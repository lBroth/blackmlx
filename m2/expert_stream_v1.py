#!/usr/bin/env python3
"""ExpertStream v1: SSD-streaming MoE for qwen3_next, with an exact
check-before-gather decode path.

Non-expert weights stay resident; routed experts stream from SSD into a fixed
set of per-layer GPU slots managed by an LRU cache. Each decode layer syncs the
router indices, ensures the needed experts are resident (fetching misses via
coalesced pread + lazy in-graph upload), then gathers on the remapped slots.
The gather on slots is bit-identical to the gather on the full stacked tensor,
so the streamed output matches the in-RAM model.

Fetch is reactive only. Predictive prefetch and a grouped-optimistic decode
lane were both measured (repeated A/B with stddev, bench/RESULTS.md) as no
faster than this exact path at batch 1, and removed. The one lever that raises
speed is more cache coverage.

Counters are deterministic (hits, misses, SSD bytes, stall, sync, evictions).
"""
from __future__ import annotations

import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx_lm.models.qwen3_next as q3n

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m1"))
from slab_index import SlabIndex, PROJS, PARTS  # noqa: E402

VERSION = "1.1"
GiB = 1024 ** 3

_ORIG_BLOCK_CALL = q3n.Qwen3NextSparseMoeBlock.__call__
_BLOCK_REGISTRY: dict[int, tuple["ExpertStreamV1", "_LayerState"]] = {}
_BLOCK_PATCHED = False


def _block_dispatch(self, x):
    ent = _BLOCK_REGISTRY.get(id(self))
    if ent is None:
        return _ORIG_BLOCK_CALL(self, x)
    es, st = ent
    return es._sync_moe(st, self, x)


def _patch_block_class():
    global _BLOCK_PATCHED
    if not _BLOCK_PATCHED:
        q3n.Qwen3NextSparseMoeBlock.__call__ = _block_dispatch
        _BLOCK_PATCHED = True


# ------------------------------------------------------------ cache rollback --





# -------------------------------------------------------------- batch reader --

def _runs(sorted_es):
    runs, s, p = [], sorted_es[0], sorted_es[0]
    for e in sorted_es[1:]:
        if e == p + 1:
            p = e
            continue
        runs.append((s, p - s + 1))
        s = p = e
    runs.append((s, p - s + 1))
    return runs


def _read_experts(idx, items, pool=None):
    """Coalesced batch read. items: iterable of (layer, expert).
    Task granularity = one RUN of consecutive experts (its 9 parts read
    serially inside the task -> one merged pread per part). Tasks fan out on
    `pool` (deep queue depth on real batches); a single run is read inline
    (no executor overhead) on single-expert decode misses.
    Returns ({(L,e): {"proj.part": np view}}, nbytes)."""
    by_layer: dict[int, set] = {}
    for L, e in items:
        by_layer.setdefault(L, set()).add(int(e))
    tasks = []
    for L, es in by_layer.items():
        for s, n in _runs(sorted(es)):
            tasks.append((L, s, n))

    def one(t):
        L, s, n = t
        bufs = []
        for p in PROJS:
            for pt in PARTS:
                ent = idx.entry(L, p, pt)
                buf = os.pread(idx._fd(ent.file_path), n * ent.expert_stride,
                               ent.expert_offset(s))
                assert len(buf) == n * ent.expert_stride, (L, p, pt, s, n)
                bufs.append((ent, p, pt, buf))
        return t, bufs

    if pool is not None and len(tasks) > 1:
        results = list(pool.map(one, tasks))
    else:
        results = [one(t) for t in tasks]

    out: dict[tuple, dict] = {}
    nbytes = 0
    for (L, s, n), bufs in results:
        for ent, p, pt, buf in bufs:
            nbytes += len(buf)
            elems = int(np.prod(ent.expert_shape))
            for j in range(n):
                out.setdefault((L, s + j), {})[f"{p}.{pt}"] = \
                    np.frombuffer(buf, dtype=ent.np_dtype, count=elems,
                                  offset=j * ent.expert_stride).reshape(ent.expert_shape)
    return out, nbytes


def _rss_gib() -> float:
    try:
        return int(os.popen(f"ps -o rss= -p {os.getpid()}").read()) / (1024 ** 2)
    except Exception:
        return float("nan")


def _zero_counters():
    return dict(p_hits=0, p_misses=0, d_hits=0, d_misses=0, evictions=0,
                ssd_bytes=0, stall_s=0.0, sync_s=0.0, moe_calls=0,
                d_syncs=0, d_tokens=0)


class _LayerState:
    __slots__ = ("layer_id", "layer_pos", "lut", "od", "free", "projs")

    def __init__(self, layer_id, layer_pos, num_experts, slots):
        self.layer_id = layer_id            # model layer index (slab key)
        self.layer_pos = layer_pos          # 0..n_moe_layers-1
        self.lut = np.full(num_experts, -1, np.int32)
        self.od = OrderedDict()             # expert -> slot, LRU -> MRU
        self.free = list(range(slots))
        self.projs = []                     # [(proj_name, qsl_module)]




class ExpertStreamV1:
    def __init__(self, model, model_ref: str, cache_gb, mode: str = "lru",
                 verbose: bool = True):
        if mode != "lru":
            raise ValueError(f"unsupported mode {mode!r}")
        self.idx = SlabIndex.load(model_ref)
        for li in self.idx.moe_layers:      # pre-open fds (thread safety)
            for p in PROJS:
                for pt in PARTS:
                    self.idx._fd(self.idx.entry(li, p, pt).file_path)

        layers = model.layers
        blocks = []
        for i, layer in enumerate(layers):
            blk = getattr(layer, "mlp", None)
            if isinstance(blk, q3n.Qwen3NextSparseMoeBlock):
                assert blk.sharding_group is None, "sharding not supported"
                blocks.append((i, layer, blk))
        ids = [i for i, _, _ in blocks]
        assert ids == self.idx.moe_layers, \
            f"layer id mismatch: model {ids[:4]}... vs slabs {self.idx.moe_layers[:4]}..."
        self.num_experts = blocks[0][2].num_experts
        assert self.num_experts == self.idx.num_experts
        self.top_k = blocks[0][2].top_k
        self.n_moe_layers = len(blocks)
        self._layers = [l for _, l, _ in blocks]

        if cache_gb in (None, "full"):
            S = self.num_experts
        else:
            S = int(float(cache_gb) * GiB / self.n_moe_layers / self.idx.bytes_per_expert)
            S = max(self.top_k, min(S, self.num_experts))
        self.slots_per_layer = S
        self.full = S >= self.num_experts
        coverage = S / self.num_experts

        self.c = _zero_counters()
        self._pool = ThreadPoolExecutor(max_workers=16)     # reactive fetch
        self._dirty: set = set()
        self._block_ids = []
        self.states: list[_LayerState] = []

        mem_active0, rss0 = mx.get_active_memory() / GiB, _rss_gib()
        t0 = time.perf_counter()
        _patch_block_class()
        for pos, (lid, layer, blk) in enumerate(blocks):
            st = _LayerState(lid, pos, self.num_experts, S)
            if not self.full:
                new_arrs = []
                for proj in PROJS:
                    qsl = getattr(blk.switch_mlp, proj)
                    for part in PARTS:
                        orig = qsl[part]
                        slot = mx.zeros((S,) + orig.shape[1:], dtype=orig.dtype)
                        setattr(qsl, part, slot)   # drops the stacked original
                        new_arrs.append(slot)
                    st.projs.append((proj, qsl))
                mx.eval(*new_arrs)
                mx.clear_cache()
                _BLOCK_REGISTRY[id(blk)] = (self, st)
                self._block_ids.append(id(blk))
            self.states.append(st)
        mx.clear_cache()
        self.install_s = time.perf_counter() - t0
        mem_active1, rss1 = mx.get_active_memory() / GiB, _rss_gib()
        self.mem_report = dict(
            active_gib_before=round(mem_active0, 2), active_gib_after=round(mem_active1, 2),
            rss_gib_before=round(rss0, 2), rss_gib_after=round(rss1, 2))
        if verbose:
            print(f"[expert_stream_v1] v{VERSION} install: {self.n_moe_layers} MoE layers, "
                  f"{S}/{self.num_experts} slots/layer ({100*coverage:.1f}% coverage), "
                  f"full_residency={self.full}, {self.install_s:.2f}s")
            print(f"[expert_stream_v1] mem: mx.active {mem_active0:.2f} -> "
                  f"{mem_active1:.2f} GiB, rss {rss0:.2f} -> {rss1:.2f} GiB")
    def _upload_lazy(self, st, fetch, parts_map):
        """Index-assign expert bytes into slots WITHOUT eval: the scatter
        joins the token graph; any gather built afterwards references the
        post-scatter version (exact), and the GPU executes it inline with the
        forward (no per-event dispatch)."""
        for e, slot in fetch:
            parts = parts_map[(st.layer_id, e)]
            for proj, qsl in st.projs:
                for part in PARTS:
                    dst = qsl[part]
                    a = mx.array(parts[f"{proj}.{part}"])
                    if a.dtype != dst.dtype:
                        a = a.view(dst.dtype)   # raw-bit u16 -> bf16
                    dst[slot] = a
        self._dirty.add(st)

    def _ensure(self, st, rows, decode):
        """v0 LRU semantics (row-by-row, victims never from the current
        rows' needed set) + coalesced QD16 fetch + lazy upload."""
        lut, od, free = st.lut, st.od, st.free
        hk, mk = ("d_hits", "d_misses") if decode else ("p_hits", "p_misses")
        c = self.c
        fetch = []
        needed = None
        for row in rows:
            for e in row:
                e = int(e)
                slot = lut[e]
                if slot >= 0:
                    c[hk] += 1
                    od.move_to_end(e)
                    continue
                c[mk] += 1
                if free:
                    slot = free.pop()
                else:
                    if needed is None:
                        needed = set(map(int, rows.flat))
                    victim = next(v for v in od if v not in needed)
                    slot = od.pop(victim)
                    lut[victim] = -1
                    c["evictions"] += 1
                lut[e] = slot
                od[e] = slot
                fetch.append((e, slot))
        if fetch:
            self._dirty.add(st)
            t0 = time.perf_counter()
            parts_map, nb = _read_experts(
                self.idx, [(st.layer_id, e) for e, _ in fetch], pool=self._pool)
            self._upload_lazy(st, fetch, parts_map)
            c["ssd_bytes"] += nb
            c["stall_s"] += time.perf_counter() - t0

    # ------------------------------------------------------------- sync lane --
    def _sync_moe(self, st, block, x):
        """Exact check-before-gather MoE forward (v0 structure + v1 fetch and
        upload path + async_eval pipelining)."""
        if self.full:
            return _ORIG_BLOCK_CALL(block, x)
        # replicate qwen3_next.py:334-341 exactly
        gates = block.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = block.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if block.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        t0 = time.perf_counter()
        inds_np = np.array(inds)            # forced sync up to this router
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
            assert inds_np.shape[0] == 1, "chunked prefill assumes batch size 1"
            parts = []
            for s, e in chunks:
                self._ensure(st, rows[s:e], False)
                slot_inds = st.lut[rows[s:e]][None].astype(np.uint32)
                parts.append(block.switch_mlp(x[:, s:e], mx.array(slot_inds)))
            y = mx.concatenate(parts, axis=1)
        y = (y * scores[..., None]).sum(axis=-2)

        shared_y = block.shared_expert(x)
        shared_y = mx.sigmoid(block.shared_expert_gate(x)) * shared_y
        out = y + shared_y
        if decode:
            mx.async_eval(out)              # keep the GPU fed during decode
        return out

    def _plan_chunks(self, rows):
        n, S = rows.shape[0], self.slots_per_layer
        if n == 1 or len(np.unique(rows)) <= S:
            return [(0, n)]
        chunks, start, cur = [], 0, set()
        for i in range(n):
            rs = set(map(int, rows[i]))
            u = cur | rs
            if len(u) > S:
                chunks.append((start, i))
                start, cur = i, rs
            else:
                cur = u
        chunks.append((start, n))
        return chunks
    # ------------------------------------------------------------- controls --
    def flush(self):
        """Cold-start the LRU state (slot contents become unreachable)."""
        if self.full:
            return
        for st in self.states:
            st.lut[:] = -1
            st.od.clear()
            st.free = list(range(self.slots_per_layer))
        self._dirty.clear()

    def reset_stats(self):
        self.c = _zero_counters()

    def stats(self):
        c = dict(self.c)
        hits = c["p_hits"] + c["d_hits"]
        misses = c["p_misses"] + c["d_misses"]
        c["hits"], c["misses"] = hits, misses
        c["hit_rate"] = hits / max(hits + misses, 1)
        c["decode_hit_rate"] = c["d_hits"] / max(c["d_hits"] + c["d_misses"], 1)
        c["ssd_gib"] = c["ssd_bytes"] / GiB
        c["syncs_per_token"] = c["d_syncs"] / max(c["d_tokens"], 1)
        c["full_residency"] = self.full
        c["slots_per_layer"] = self.slots_per_layer
        c["coverage"] = self.slots_per_layer / self.num_experts
        return c

    def uninstall(self):
        for bid in self._block_ids:
            _BLOCK_REGISTRY.pop(bid, None)
        self._block_ids = []
        self._pool.shutdown(wait=False)
        self.idx.close()


def install(model, model_ref: str, cache_gb, mode: str = "lru",
            verbose: bool = True) -> ExpertStreamV1:
    """cache_gb: float (GiB, split evenly across MoE layers) or "full"/None."""
    return ExpertStreamV1(model, model_ref, cache_gb, mode=mode, verbose=verbose)
