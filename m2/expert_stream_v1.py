#!/usr/bin/env python3
"""ExpertStream v1: SSD-streaming MoE for qwen3_next, with an exact
check-before-gather decode path.

Non-expert weights stay resident; routed experts stream from SSD into a fixed
set of per-layer GPU slots managed by an LRU cache. Each decode layer syncs the
router indices, ensures the needed experts are resident (fetching misses via
coalesced pread + lazy in-graph upload), then gathers on the remapped slots.
The gather on slots is bit-identical to the gather on the full stacked tensor,
so the streamed output matches the in-RAM model.

Options (all default to the exact, simple path):
  - prefetch: predictive host-staging of next-layer experts. Default OFF; a
    repeated A/B (bench/RESULTS.md) found it does not speed up batch-1 decode.
    It reduces SSD traffic, so it is exposed as an opt-in wear lever. Prefetch
    never touches GPU state; the synchronous miss check stays authoritative.
  - policy: per-layer prefetch tuning loaded from prefetch_policy_*.json.
  - lane=opt: a grouped-optimistic decode lane with replay-on-miss. Identity
    PASS but measured no faster than sync; kept selectable, not default.

Counters are deterministic (hits, misses, SSD bytes, stall, sync, evictions).
Env: ESV1_NO_ASYNC=1 disables per-layer async_eval.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx_lm.models.qwen3_next as q3n

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m1"))
from slab_index import SlabIndex, PROJS, PARTS  # noqa: E402

VERSION = "1.1"
GiB = 1024 ** 3
OPT_COVERAGE = 0.60          # auto lane threshold (S / num_experts)
PF_SKIP_EDGE = 4             # legacy: skip first/last N layers as pf targets
PF_CHUNK = 4                 # experts per background read task
# feedback-throttle defaults (overridable via "throttle" in the policy json,
# top-level or per operating point): floor must sit BELOW the lowest tuned
# per-layer expected precision (0.056 at 80B S390 balanced) so it only trips
# when hardware behaves worse than the offline sim.
THROTTLE_DEFAULTS = dict(floor=0.03, window=256, recover=1)
NO_ASYNC = os.environ.get("ESV1_NO_ASYNC") == "1"   # A/B: disable per-layer async_eval

_ORIG_BLOCK_CALL = q3n.Qwen3NextSparseMoeBlock.__call__
_BLOCK_REGISTRY: dict[int, tuple["ExpertStreamV1", "_LayerState"]] = {}
_LAYER_REGISTRY: dict[int, tuple["ExpertStreamV1", "_LayerState"]] = {}
_ORIG_LAYER_CALLS: dict[type, object] = {}
_BLOCK_PATCHED = False


def _block_dispatch(self, x):
    ent = _BLOCK_REGISTRY.get(id(self))
    if ent is None:
        return _ORIG_BLOCK_CALL(self, x)
    es, st = ent
    return es._sync_moe(st, self, x)


def _layer_dispatch(self, x, mask=None, cache=None):
    ent = _LAYER_REGISTRY.get(id(self))
    orig = _ORIG_LAYER_CALLS[type(self)]
    if ent is None:
        return orig(self, x, mask, cache)
    es, st = ent
    if x.shape[1] != 1:
        # prefill / batched forward: exact per-layer sync path via the block
        # dispatcher (chunk-planned, v0 semantics)
        if self.is_linear:
            r = self.linear_attn(self.input_layernorm(x), mask, cache)
        else:
            r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))
    return es._sync_pf_layer(st, self, x, mask, cache)


def _patch_block_class():
    global _BLOCK_PATCHED
    if not _BLOCK_PATCHED:
        q3n.Qwen3NextSparseMoeBlock.__call__ = _block_dispatch
        _BLOCK_PATCHED = True


def _patch_layer_class(cls):
    if cls not in _ORIG_LAYER_CALLS:
        _ORIG_LAYER_CALLS[cls] = cls.__call__
        cls.__call__ = _layer_dispatch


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
                warm_bytes=0, warm_s=0.0,
                prefetch_hits=0, prefetch_wasted_bytes=0, prefetch_issued=0,
                prefetch_bytes=0, d_syncs=0, d_tokens=0,
                replays=0, replay_layers=0, fired_groups=0)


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
                 lane: str = "auto", group_size: int = 4,
                 prefetch: str = "off", policy: str = "frugal",
                 verbose: bool = True):
        if mode != "lru":
            raise ValueError(f"unsupported mode {mode!r}")
        assert lane in ("auto", "sync", "opt")
        assert prefetch in ("auto", "on", "off")
        assert policy in ("balanced", "frugal", "legacy")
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

        if self.full:
            self.lane = "full"
        elif lane == "auto":
            # the sync lane is the exact default; the optimistic lane is not
            # faster in measurement, so auto resolves to sync.
            self.lane = "sync"
        else:
            self.lane = "sync"          # opt lane removed; sync is the only path
        # Prefetch is opt-in only. A repeated A/B with stddev found it does not
        # improve batch-1 decode throughput; it reduces SSD traffic, so it is
        # kept as a wear lever. "auto" resolves to off.
        self.pf_on = (prefetch == "on")

        self.c = _zero_counters()
        self._pool = ThreadPoolExecutor(max_workers=16)     # reactive fetch
        self._pf_pool = ThreadPoolExecutor(max_workers=8)   # prefetch reads
        self._pf_inflight: set = set()
        self._pf_done: deque = deque()
        self._pf_epoch = 0
        self._pred_m = int(os.environ.get("ESV1_PRED_M", 2 * self.top_k))
        self._pf_cap = 16 * self._pred_m   # in-flight expert cap (=320 at 2k, top-10)
        self._pf_skip = set(range(PF_SKIP_EDGE)) | \
            set(range(self.n_moe_layers - PF_SKIP_EDGE, self.n_moe_layers))
        # ---- v1.1 tuned per-layer policy (staging-only; legacy = fixed-2k) --
        self.policy = "legacy"
        self._pf_m = None            # per-layer EFFECTIVE width (throttled)
        self._pf_m_pol = None        # tuned widths (throttle recovery ceiling)
        self._pf_tau = None          # per-layer prob thresholds
        self._pf_issued_l = np.zeros(self.n_moe_layers, np.int64)
        self._pf_hits_l = np.zeros(self.n_moe_layers, np.int64)
        self._thr_wi = np.zeros(self.n_moe_layers, np.int64)   # window issued
        self._thr_wh = np.zeros(self.n_moe_layers, np.int64)   # window hits
        self._thr_floor = THROTTLE_DEFAULTS["floor"]
        self._thr_window = THROTTLE_DEFAULTS["window"]
        self._thr_recover = THROTTLE_DEFAULTS["recover"]
        self._policy_note = ", policy=legacy" if self.pf_on else ""
        if self.pf_on and not self.full and policy != "legacy":
            self._load_policy(model_ref, policy)
        self._dirty: set = set()
        self._sp_pending: list = []     # sync-lane d2 pred nodes, one layer behind
        self._staged: OrderedDict = OrderedDict()   # (pos, e) -> host parts
        self._stage_cap = 192           # ~<=250 MiB of host staging
        self._block_ids = []
        self._layer_ids = []
        self.states: list[_LayerState] = []

        mem_active0, rss0 = mx.get_active_memory() / GiB, _rss_gib()
        t0 = time.perf_counter()
        _patch_block_class()
        if not self.full:
            _patch_layer_class(type(layers[0]))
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
                _LAYER_REGISTRY[id(layer)] = (self, st)
                self._layer_ids.append(id(layer))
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
                  f"prefetch={'on' if self.pf_on else 'off'}{self._policy_note}, "
                  f"full_residency={self.full}, {self.install_s:.2f}s")
            print(f"[expert_stream_v1] mem: mx.active {mem_active0:.2f} -> "
                  f"{mem_active1:.2f} GiB, rss {rss0:.2f} -> {rss1:.2f} GiB")

    # --------------------------------------------------------- tuned policy --
    def _load_policy(self, model_ref, name):
        """Load per-layer (enabled, m, tau) from the model-appropriate tuner
        json. Any failure (missing file, layer-count mismatch, missing policy)
        falls back to legacy fixed-2k behavior."""
        tag = "35b" if "35B" in model_ref else "80b"
        path = Path(__file__).resolve().parent / f"prefetch_policy_{tag}.json"
        if not path.exists():
            self._policy_note = f", policy={name}->legacy (no {path.name})"
            return
        try:
            d = json.loads(path.read_text())
            if d["n_layers"] != self.n_moe_layers:
                raise ValueError(f"policy n_layers {d['n_layers']} != "
                                 f"model {self.n_moe_layers}")
            opn, op = min(d["operating_points"].items(),
                          key=lambda kv: abs(kv[1]["slots_per_layer"]
                                             - self.slots_per_layer))
            pl = op[name]["per_layer"]
            m = np.zeros(self.n_moe_layers, np.int64)
            tau = np.zeros(self.n_moe_layers, np.float64)
            for k, v in pl.items():
                if v["enabled"]:
                    m[int(k)] = int(v["m"])
                    tau[int(k)] = float(v["tau"] or 0.0)
            if not (m > 0).any():
                raise ValueError("policy enables no layers")
        except Exception as ex:
            self._policy_note = f", policy={name}->legacy ({ex})"
            return
        self.policy = name
        self._pf_m_pol = m
        self._pf_m = m.copy()
        self._pf_tau = tau
        self._pf_skip = set(np.nonzero(m == 0)[0].tolist())
        thr = {**THROTTLE_DEFAULTS, **(d.get("throttle") or {}),
               **(op.get("throttle") or {})}
        self._thr_floor = float(thr["floor"])
        self._thr_window = int(thr["window"])
        self._thr_recover = int(thr["recover"])
        self._policy_note = (f", policy={name} ({opn}, {int((m > 0).sum())} "
                             f"layers, thr {self._thr_floor}/{self._thr_window})")

    # ---------------------------------------------------------- fetch/upload --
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
        staged_hits = []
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
                parts = self._staged.pop((st.layer_pos, e), None)
                if parts is not None:       # background read already landed:
                    c["prefetch_hits"] += 1  # pay only the upload, not the SSD
                    self._pf_hits_l[st.layer_pos] += 1
                    self._thr_wh[st.layer_pos] += 1
                    staged_hits.append((e, slot, parts))
                else:
                    fetch.append((e, slot))
        if fetch or staged_hits:
            self._dirty.add(st)
            t0 = time.perf_counter()
            if staged_hits:
                self._upload_lazy(st, [(e, s) for e, s, _ in staged_hits],
                                  {(st.layer_id, e): p for e, _, p in staged_hits})
            if fetch:
                parts_map, nb = _read_experts(
                    self.idx, [(st.layer_id, e) for e, _ in fetch], pool=self._pool)
                self._upload_lazy(st, fetch, parts_map)
                c["ssd_bytes"] += nb
            c["stall_s"] += time.perf_counter() - t0

    # ------------------------------------------------------------- sync lane --
    def _sync_moe(self, st, block, x):
        """Exact check-before-gather MoE forward (v0 structure + v1 fetch and
        upload path + async_eval pipelining). Also serves opt-lane prefill and
        opt-lane replay layers."""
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

        pend, self._sp_pending = self._sp_pending, []
        t0 = time.perf_counter()
        if pend:
            # ONE dispatch forces this router AND the d2 predictor GEMVs
            # built one layer earlier (C == B measured: eval+copy == np.array)
            mx.eval(inds, *[n for ent in pend for n in ent[1:] if n is not None])
        inds_np = np.array(inds)            # forced sync up to this router
        self.c["sync_s"] += time.perf_counter() - t0
        self.c["moe_calls"] += 1
        rows = inds_np.reshape(-1, inds_np.shape[-1])
        decode = rows.shape[0] == 1
        if decode:
            self.c["d_syncs"] += 1
            if self.lane == "sync" and st.layer_pos == 0:
                self.c["d_tokens"] += 1
        if self.pf_on and self.lane == "sync" and decode:
            # apply landed prefetches BEFORE the miss check (warm-only: the
            # check below stays the synchronous authority), then issue reads
            # for the freshly harvested d2 predictions (target layer_pos+1
            # relative to here; window = one layer of compute)
            self._pf_drain()
            self._pf_issue(pend)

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
        if decode and not NO_ASYNC:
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

    # -------------------------------------------------------------- opt lane --


    def _sync_pf_layer(self, st, layer, x, mask, cache):
        """Sync-lane decode layer: exact original body (mlp routes through the
        block dispatcher); when prefetch is forced on, additionally builds the
        d2 predictor p2[L+2] = gate_{L+2}(postln_{L+2}(x_L)) as a side-branch
        (byte-identical main path). The node is harvested by the NEXT layer's
        sync eval (no extra dispatch)."""
        if self.pf_on:
            tpos = st.layer_pos + 2
            if tpos < self.n_moe_layers and tpos not in self._pf_skip:
                tl = self._layers[tpos]
                logits = tl.mlp.gate(tl.post_attention_layernorm(x))
                self._sp_pending.append(self._pred_node(tpos, logits))
        if layer.is_linear:
            r = layer.linear_attn(layer.input_layernorm(x), mask, cache)
        else:
            r = layer.self_attn(layer.input_layernorm(x), mask, cache)
        h = x + r
        return h + layer.mlp(layer.post_attention_layernorm(h))


    # -------------------------------------------------------------- prefetch --
    def _pred_node(self, tpos, logits):
        """Build the harvestable predictor node(s) for target layer tpos.
        Legacy: top-_pred_m of the raw d2 logits (v1.0 behavior, no probs).
        Tuned policy: per-layer width m on softmax probs + the top-m prob
        values, so _pf_issue can apply the tuner's tau threshold (stage iff
        rank < m AND softmax >= tau). Staging-only side branch either way."""
        if self._pf_m is None:
            top = mx.argpartition(logits, kth=-self._pred_m,
                                  axis=-1)[..., -self._pred_m:]
            return (self.states[tpos], top, None)
        m = int(self._pf_m[tpos])
        probs = mx.softmax(logits, axis=-1, precise=True)
        top = mx.argpartition(probs, kth=-m, axis=-1)[..., -m:]
        vals = mx.take_along_axis(probs, top, axis=-1).astype(mx.float32)
        return (self.states[tpos], top, vals)   # fp32: bf16 has no np dtype


    def _pf_issue(self, pred_nodes):
        for st_t, node, vnode in pred_nodes:
            if len(self._pf_inflight) > self._pf_cap:
                break
            pos = st_t.layer_pos
            want = np.array(node).reshape(-1)
            if vnode is not None:           # tuned policy: tau filter, most
                vals = np.array(vnode).reshape(-1)      # probable issued first
                order = np.argsort(-vals)
                tau = self._pf_tau[pos]
                want = want[order[vals[order] >= tau]]
            need = [int(e) for e in want
                    if st_t.lut[int(e)] < 0
                    and (pos, int(e)) not in self._pf_inflight
                    and (pos, int(e)) not in self._staged]
            if vnode is not None:
                self._throttle(pos, len(need))
            if not need:
                continue
            for e in need:
                self._pf_inflight.add((pos, e))
            self.c["prefetch_issued"] += len(need)
            self._pf_issued_l[pos] += len(need)
            for i in range(0, len(need), PF_CHUNK):   # small tasks -> deep QD
                fut = self._pf_pool.submit(self._pf_read, self._pf_epoch,
                                           pos, st_t.layer_id,
                                           tuple(need[i:i + PF_CHUNK]))
                fut.add_done_callback(self._pf_done.append)

    def _throttle(self, pos, n_issued):
        """Rolling per-layer precision feedback (tuned policy only): counters
        halve instead of resetting (EWMA over ~2 windows). Below the floor
        the layer's effective width halves (min 2); a clean window recovers
        +recover back toward the tuned width."""
        wi, wh = self._thr_wi, self._thr_wh
        wi[pos] += n_issued
        if wi[pos] < self._thr_window:
            return
        prec = wh[pos] / wi[pos]
        if prec < self._thr_floor:
            self._pf_m[pos] = max(2, int(self._pf_m[pos]) // 2)
        elif self._pf_m[pos] < self._pf_m_pol[pos]:
            self._pf_m[pos] = min(int(self._pf_m_pol[pos]),
                                  int(self._pf_m[pos]) + self._thr_recover)
        wi[pos] //= 2
        wh[pos] //= 2

    def _pf_read(self, epoch, pos, layer_id, experts):
        # worker thread: os.pread + numpy ONLY (no mx calls off-main-thread)
        parts_map, nb = _read_experts(self.idx, [(layer_id, e) for e in experts])
        return epoch, pos, layer_id, parts_map, nb

    def _pf_drain(self, cur_positions=frozenset()):
        """Main thread only: move completed background reads into the HOST
        staging area. Prefetch never touches GPU cache state — a staged
        expert is uploaded only when the synchronous miss check demands it
        (_ensure), so a wrong prediction costs zero GPU/main-thread work and
        a right one skips only the SSD read."""
        c = self.c
        bpe = self.idx.bytes_per_expert
        staged = self._staged
        while self._pf_done:
            fut = self._pf_done.popleft()
            epoch, pos, layer_id, parts_map, nb = fut.result()
            st = self.states[pos]
            c["prefetch_bytes"] += nb
            for (L, e), parts in parts_map.items():
                self._pf_inflight.discard((pos, e))
                if epoch != self._pf_epoch or st.lut[e] >= 0:
                    c["prefetch_wasted_bytes"] += bpe   # flushed / resident
                    continue
                staged[(pos, e)] = parts
        while len(staged) > self._stage_cap:            # prune oldest
            staged.popitem(last=False)
            c["prefetch_wasted_bytes"] += bpe

    # ------------------------------------------------------------- controls --
    def flush(self):
        """Cold-start the LRU state (slot contents become unreachable)."""
        if self.full:
            return
        self._pf_epoch += 1
        self._pf_inflight.clear()
        self._pf_done.clear()
        self._sp_pending.clear()
        self._staged.clear()
        for st in self.states:
            st.lut[:] = -1
            st.od.clear()
            st.free = list(range(self.slots_per_layer))
        self._dirty.clear()

    def reset_stats(self):
        self.c = _zero_counters()
        self._pf_issued_l[:] = 0
        self._pf_hits_l[:] = 0
        # throttle windows/widths are runtime adaptation, NOT stats: kept

    def stats(self):
        c = dict(self.c)
        hits = c["p_hits"] + c["d_hits"]
        misses = c["p_misses"] + c["d_misses"]
        c["hits"], c["misses"] = hits, misses
        c["hit_rate"] = hits / max(hits + misses, 1)
        c["decode_hit_rate"] = c["d_hits"] / max(c["d_hits"] + c["d_misses"], 1)
        c["ssd_gib"] = c["ssd_bytes"] / GiB
        c["prefetch_gib"] = c["prefetch_bytes"] / GiB
        c["prefetch_wasted_gib"] = c["prefetch_wasted_bytes"] / GiB
        c["prefetch_precision"] = c["prefetch_hits"] / max(c["prefetch_issued"], 1)
        c["ssd_total_gib"] = (c["ssd_bytes"] + c["prefetch_bytes"]) / GiB
        c["syncs_per_token"] = c["d_syncs"] / max(c["d_tokens"], 1)
        c["full_residency"] = self.full
        c["slots_per_layer"] = self.slots_per_layer
        c["coverage"] = self.slots_per_layer / self.num_experts
        c["lane"] = self.lane
        c["prefetch_on"] = self.pf_on
        c["policy"] = self.policy
        c["pf_layers"] = [[int(i), int(h)] for i, h in
                          zip(self._pf_issued_l, self._pf_hits_l)]
        if self._pf_m is not None:
            c["pf_m_eff"] = [int(m) for m in self._pf_m]
        return c

    def uninstall(self):
        for bid in self._block_ids:
            _BLOCK_REGISTRY.pop(bid, None)
        for lid in self._layer_ids:
            _LAYER_REGISTRY.pop(lid, None)
        self._block_ids = []
        self._layer_ids = []
        self._pool.shutdown(wait=False)
        self._pf_pool.shutdown(wait=False)
        self.idx.close()


def install(model, model_ref: str, cache_gb, mode: str = "lru",
            lane: str = "sync", group_size: int = 4, prefetch: str = "off",
            policy: str = "frugal", verbose: bool = True) -> ExpertStreamV1:
    """cache_gb: float (GiB, split evenly across MoE layers) or "full"/None.
    lane: sync (default, exact) | opt (grouped-optimistic, no faster, kept for
    A/B). prefetch: off (default) | on (opt-in SSD-wear lever, no decode
    speedup). policy: frugal | balanced (tuned per-layer from
    m2/prefetch_policy_*.json) | legacy."""
    return ExpertStreamV1(model, model_ref, cache_gb, mode=mode, lane=lane,
                          group_size=group_size, prefetch=prefetch,
                          policy=policy, verbose=verbose)
