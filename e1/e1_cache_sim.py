#!/usr/bin/env python3
"""E1 — offline expert-cache simulator, trace-driven.

Input: .npz trace with:
  topk        : int32 [n_layers, n_tokens, k]   expert ids chosen per layer per token
  meta (json) : num_experts, n_layers, bytes_per_expert (per single expert, quantized)

Simulates a cache over (layer, expert) keys with byte capacity, and reports per
(policy, capacity, grouping):
  hit_rate          : fraction of expert-uses served from cache
  bytes_per_token   : SSD traffic per generated token (THE budget number)
  bytes_per_round   : with union-gamma grouping (verify-union), traffic per round

Prefetch is not modeled: it hides latency, it does not reduce bytes, so the
bytes-per-token here come from real cache misses only.
"""
import argparse, json, sys
from collections import OrderedDict, defaultdict, deque

import numpy as np


class LRU:
    def __init__(self, slots):
        self.slots = slots
        self.d = OrderedDict()

    def access(self, key):
        if key in self.d:
            self.d.move_to_end(key)
            return True
        return False

    def insert(self, key):
        if key in self.d:
            self.d.move_to_end(key)
            return
        if len(self.d) >= self.slots:
            self.d.popitem(last=False)
        self.d[key] = True


class LFUDecay:
    """LFU with exponential decay: freq halves every `halflife` insertions."""

    def __init__(self, slots, halflife=2000):
        self.slots = slots
        self.freq = {}
        self.clock = 0
        self.decay_every = halflife
        self.mult = 0.5

    def _tick(self):
        self.clock += 1
        if self.clock % self.decay_every == 0:
            for k in self.freq:
                self.freq[k] *= self.mult

    def access(self, key):
        self._tick()
        if key in self.freq:
            self.freq[key] += 1.0
            return True
        return False

    def insert(self, key):
        if key in self.freq:
            self.freq[key] += 1.0
            return
        if len(self.freq) >= self.slots:
            victim = min(self.freq, key=self.freq.get)
            del self.freq[victim]
        self.freq[key] = 1.0


class S3FIFO:
    """Simplified S3-FIFO: small FIFO (10%), main FIFO (90%), ghost of small."""

    def __init__(self, slots):
        self.small_cap = max(1, slots // 10)
        self.main_cap = slots - self.small_cap
        self.small = deque()
        self.main = deque()
        self.small_set = set()
        self.main_set = set()
        self.ghost = OrderedDict()
        self.ghost_cap = self.main_cap
        self.freq = defaultdict(int)

    def access(self, key):
        if key in self.small_set or key in self.main_set:
            self.freq[key] = min(self.freq[key] + 1, 3)
            return True
        return False

    def _evict_main(self):
        while len(self.main) >= self.main_cap:
            k = self.main.popleft()
            if self.freq[k] > 0:
                self.freq[k] -= 1
                self.main.append(k)
            else:
                self.main_set.discard(k)

    def _evict_small(self):
        while len(self.small) >= self.small_cap:
            k = self.small.popleft()
            self.small_set.discard(k)
            if self.freq[k] > 1:
                self._evict_main()
                self.main.append(k)
                self.main_set.add(k)
            else:
                self.ghost[k] = True
                if len(self.ghost) > self.ghost_cap:
                    self.ghost.popitem(last=False)

    def insert(self, key):
        if key in self.small_set or key in self.main_set:
            return
        if key in self.ghost:
            del self.ghost[key]
            self._evict_main()
            self.main.append(key)
            self.main_set.add(key)
        else:
            self._evict_small()
            self.small.append(key)
            self.small_set.add(key)
        self.freq[key] = 0


POLICIES = {"lru": LRU, "lfu": LFUDecay, "s3fifo": S3FIFO}


def simulate(topk, bytes_per_expert, cache_gb, policy_name, gamma=0):
    n_layers, n_tokens, k = topk.shape
    slots = int(cache_gb * 1024**3 / bytes_per_expert)
    cache = POLICIES[policy_name](slots)

    uses = 0
    hits = 0
    miss_bytes = 0
    round_bytes = []

    group = max(1, gamma + 1) if gamma else 1
    t = 0
    while t < n_tokens:
        tokens = range(t, min(t + group, n_tokens))
        this_round_bytes = 0
        for layer in range(n_layers):
            # union of experts needed at this layer across the round (verify-union)
            needed = set()
            for tok in tokens:
                for e in topk[layer, tok]:
                    needed.add(int(e))
            for e in needed:
                key = (layer, e)
                uses += 1
                if cache.access(key):
                    hits += 1
                else:
                    miss_bytes += bytes_per_expert
                    this_round_bytes += bytes_per_expert
                    cache.insert(key)
        round_bytes.append(this_round_bytes)
        t += group

    n_rounds = len(round_bytes)
    return {
        "policy": policy_name,
        "cache_gb": cache_gb,
        "gamma": gamma,
        "hit_rate": round(hits / max(uses, 1), 4),
        "gb_per_token": round(miss_bytes / max(n_tokens, 1) / 1024**3, 4),
        "gb_per_round": round(sum(round_bytes) / max(n_rounds, 1) / 1024**3, 4),
        "gb_per_round_token": round(sum(round_bytes) / max(n_rounds, 1) / group / 1024**3, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", help=".npz trace file")
    ap.add_argument("--policies", default="lru,lfu,s3fifo")
    ap.add_argument("--cache-gb", default="15,20,24,28,30")
    ap.add_argument("--gammas", default="0,2,4,8")
    ap.add_argument("--ssd-gbs", type=float, default=11.0, help="sustained SSD GB/s")
    ap.add_argument("--bytes-per-expert", type=int, default=None,
                    help="quantized bytes per expert per layer; overrides the "
                         "trace meta. Required if the trace omits it.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    z = np.load(a.trace, allow_pickle=False)  # trace is a plain int array + str
    topk = z["topk"]
    meta = json.loads(str(z["meta"]))
    bpe = a.bytes_per_expert or meta.get("bytes_per_expert")
    if bpe is None:
        ap.error("trace has no 'bytes_per_expert'; pass --bytes-per-expert "
                 "(e.g. 11010048 for the 80B Q4, ~10.5 MB/expert)")
    n_layers, n_tokens, k = topk.shape
    total_expert_gb = meta["num_experts"] * n_layers * bpe / 1024**3
    print(f"trace: {n_tokens} tokens, {n_layers} layers, top-{k}, "
          f"{meta['num_experts']} experts/layer, {bpe/1024**2:.1f} MB/expert, "
          f"expert pool {total_expert_gb:.1f} GB")

    rows = []
    for pol in a.policies.split(","):
        for cgb in [float(x) for x in a.cache_gb.split(",")]:
            for g in [int(x) for x in a.gammas.split(",")]:
                r = simulate(topk, bpe, cgb, pol, g)
                tok_s = a.ssd_gbs / r["gb_per_round_token"] if r["gb_per_round_token"] > 0 else float("inf")
                r["ssd_bound_tok_s"] = round(min(tok_s, 9999), 1)
                rows.append(r)
                print(f"{pol:>7} cache={cgb:>5.1f}GB gamma={g}: hit={r['hit_rate']:.3f} "
                      f"GB/tok={r['gb_per_token']:.3f} GB/tok(union)={r['gb_per_round_token']:.3f} "
                      f"-> SSD-bound {r['ssd_bound_tok_s']} tok/s", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
