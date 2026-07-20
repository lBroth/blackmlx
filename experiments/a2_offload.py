#!/usr/bin/env python3
"""A2 coalesced-expert offload for the ExpertStream engine.

Experiment (branch experiment/a2-coalesced-offload). Reads each cold expert as
ONE contiguous block from doramirdor's coalesced side-file instead of nine
scattered preads from the model shards, and slices the nine sub-tensors out of
the block in memory.

Why this is genuine A2 and not the block-cache trick I refused on mabaeyens'
enable_offload: our engine fetches at the MoE-block dispatch (ExpertStreamV1
knows the whole set of selected experts for the layer before it reads), so one
read per expert serving all three projections is the natural shape here, not an
extra cache layered over per-module LRUs. Nothing in the engine's cache or
eviction logic changes; only the byte source and the read count do.

dtype and shape come from the same SlabIndex the stock path uses, so the arrays
are byte-identical and type-identical to stock. The only variables are the
source file and the number of preads: 9 per cold expert -> 1.
"""

import json
import os
from pathlib import Path

import numpy as np

import expert_stream_v1 as v1
from slab_index import PROJS, PARTS


class A2SideFile:
    """Opens the coalesced side-file and maps (layer_id, expert) to a block read."""

    def __init__(self, sidefile: str, slab):
        self.slab = slab
        self.fd = os.open(sidefile, os.O_RDONLY)
        manifest = json.loads(Path(sidefile + ".manifest.json").read_text())
        # manifest layers are positional (0..n_moe-1); map real layer_id -> position
        self.pos_of = {lid: i for i, lid in enumerate(slab.moe_layers)}
        self.layers = manifest["layers"]
        self.block_bytes = self.layers[0]["block_bytes"]
        # per (layer position) -> {proj.part: (rel_in_block, size, np_dtype, shape)}
        self.sub_map = []
        for L in self.layers:
            m = {}
            for s in L["subs"]:
                ent = slab.entry(self._lid_of(L["layer"]), s["proj"], s["sub"])
                m[f"{s['proj']}.{s['sub']}"] = (
                    s["rel"], s["size"], ent.np_dtype, ent.expert_shape,
                    int(np.prod(ent.expert_shape)),
                )
            self.sub_map.append((m, L["expert_offset"]))

    def _lid_of(self, pos):
        return self.slab.moe_layers[pos]

    def close(self):
        os.close(self.fd)


def make_read_experts_a2(a2: A2SideFile):
    """Return a drop-in replacement for v1._read_experts backed by the side-file."""

    def _read_experts_a2(idx, items, pool=None):
        by_layer: dict[int, set] = {}
        for L, e in items:
            by_layer.setdefault(L, set()).add(int(e))
        tasks = []
        for L, es in by_layer.items():
            for s, n in v1._runs(sorted(es)):
                tasks.append((L, s, n))

        def one(t):
            L, s, n = t
            _, offsets = a2.sub_map[a2.pos_of[L]]
            # one pread for the whole run of consecutive expert blocks
            buf = os.pread(a2.fd, n * a2.block_bytes, offsets[s])
            assert len(buf) == n * a2.block_bytes, (L, s, n)
            return t, buf

        # fan out runs on the same pool the stock reader uses, so prefill (many
        # runs) is not serialized here while stock parallelizes it
        if pool is not None and len(tasks) > 1:
            results = list(pool.map(one, tasks))
        else:
            results = [one(t) for t in tasks]

        out: dict[tuple, dict] = {}
        nbytes = 0
        for (L, s, n), buf in results:
            nbytes += len(buf)
            sub_map, _ = a2.sub_map[a2.pos_of[L]]
            for j in range(n):
                base = j * a2.block_bytes
                d = out.setdefault((L, s + j), {})
                for key, (rel, size, dt, shape, elems) in sub_map.items():
                    d[key] = np.frombuffer(
                        buf, dtype=dt, count=elems, offset=base + rel
                    ).reshape(shape)
        return out, nbytes

    return _read_experts_a2


def install_a2(sidefile: str, slab):
    """Monkey-patch the engine's expert reader to use the A2 side-file.
    Returns the A2SideFile handle and the original reader so the caller can restore."""
    a2 = A2SideFile(sidefile, slab)
    original = v1._read_experts
    v1._read_experts = make_read_experts_a2(a2)
    return a2, original
