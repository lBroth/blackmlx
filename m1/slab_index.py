#!/usr/bin/env python3
"""slab_index — direct safetensors slab reader for stacked MoE expert weights.

Parses .safetensors JSON headers (never loads tensors) of an MLX MoE checkpoint
and indexes, for every MoE layer i / projection p in {gate_proj, up_proj,
down_proj} / part in {weight, scales, biases}, the exact byte region of each
expert's slice.  Expert weights are stacked on axis 0 ([n_experts, rows, cols],
row-major, contiguous), so expert e of a tensor is one contiguous byte range and
can be fetched with a single os.pread.

Handles both local target models:
  qwen3_5_moe (35B):  language_model.model.layers.N.mlp.switch_mlp.{p}.{part}
  qwen3_next  (80B):  model.layers.N.mlp.switch_mlp.{p}.{part}

API:
  idx = SlabIndex.load(model_dir_or_repo_id, nocache=False)
  idx.n_moe_layers, idx.moe_layers, idx.num_experts, idx.bytes_per_expert
  idx.read_expert(layer, expert_id) -> {"gate_proj.weight": np.ndarray, ...}
      (9 arrays; U32 weights as np.uint32, BF16 scales/biases as raw-bit
       np.uint16 — numpy has no bfloat16; bits are identical to disk/GPU form)
  idx.entry(layer, proj, part) -> SlabEntry(file_path, data_offset_start,
      dtype, full_shape, bytes_per_expert_slice, expert_stride)
  idx.close()

Self-test (validates 3 random (layer, expert) pairs against mx.load ground
truth and measures single-expert read latency):
  .venv/bin/python slab_index.py --selftest <repo_id_or_dir>
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")

_NAME_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)

_DTYPE_BYTES = {"U32": 4, "I32": 4, "F32": 4, "BF16": 2, "F16": 2, "U16": 2, "U8": 1}
# numpy view used for the returned array (BF16 -> raw-bit uint16)
_DTYPE_NP = {"U32": np.uint32, "I32": np.int32, "F32": np.float32,
             "BF16": np.uint16, "F16": np.float16, "U16": np.uint16, "U8": np.uint8}


@dataclass(frozen=True)
class SlabEntry:
    file_path: str
    data_offset_start: int      # absolute byte offset of the tensor in the file
    dtype: str                  # safetensors dtype string, e.g. "U32", "BF16"
    full_shape: tuple           # (n_experts, rows, cols)
    bytes_per_expert_slice: int  # bytes of one expert's [rows, cols] slice
    expert_stride: int          # byte stride between consecutive experts (== slice, contiguous)

    def expert_offset(self, expert_id: int) -> int:
        return self.data_offset_start + expert_id * self.expert_stride

    @property
    def expert_shape(self) -> tuple:
        return self.full_shape[1:]

    @property
    def np_dtype(self):
        return _DTYPE_NP[self.dtype]


def _resolve_model_dir(model_dir_or_repo_id: str) -> Path:
    p = Path(model_dir_or_repo_id).expanduser()
    if p.is_dir():
        return p
    # repo id -> HF cache snapshot dir, offline
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_dir_or_repo_id, local_files_only=True,
                                  allow_patterns=["*.safetensors", "*.json"]))


def _parse_header(path: Path):
    """Return (header_dict, data_section_start) reading only the JSON header."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


class SlabIndex:
    def __init__(self, model_dir: Path, nocache: bool = False):
        self.model_dir = Path(model_dir)
        self.nocache = nocache
        self._fds: dict[str, int] = {}
        # entries[layer][proj][part] -> SlabEntry
        self.entries: dict[int, dict[str, dict[str, SlabEntry]]] = {}

        for st in sorted(self.model_dir.glob("*.safetensors")):
            hdr, data_start = _parse_header(st)
            for name, info in hdr.items():
                m = _NAME_RE.match(name)
                if not m:
                    continue
                layer, proj, part = int(m.group(1)), m.group(2), m.group(3)
                shape = tuple(info["shape"])
                dtype = info["dtype"]
                total = info["data_offsets"][1] - info["data_offsets"][0]
                assert total == int(np.prod(shape)) * _DTYPE_BYTES[dtype], name
                n_exp = shape[0]
                per_exp = total // n_exp
                self.entries.setdefault(layer, {}).setdefault(proj, {})[part] = \
                    SlabEntry(str(st), data_start + info["data_offsets"][0],
                              dtype, shape, per_exp, per_exp)

        if not self.entries:
            raise ValueError(f"no switch_mlp tensors found under {model_dir}")
        self.moe_layers = sorted(self.entries)
        self.n_moe_layers = len(self.moe_layers)
        self.num_experts = next(iter(self.entries.values()))["gate_proj"]["weight"].full_shape[0]
        # sanity: every layer has all 9 parts and same expert count
        for li, projs in self.entries.items():
            for p in PROJS:
                for pt in PARTS:
                    e = projs[p][pt]
                    assert e.full_shape[0] == self.num_experts, (li, p, pt)
        l0 = self.entries[self.moe_layers[0]]
        self.bytes_per_expert = sum(l0[p][pt].bytes_per_expert_slice
                                    for p in PROJS for pt in PARTS)

    @classmethod
    def load(cls, model_dir_or_repo_id: str, nocache: bool = False) -> "SlabIndex":
        return cls(_resolve_model_dir(model_dir_or_repo_id), nocache=nocache)

    def entry(self, layer: int, proj: str, part: str) -> SlabEntry:
        return self.entries[layer][proj][part]

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            if self.nocache:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self._fds[path] = fd
        return fd

    def read_expert(self, layer: int, expert_id: int) -> dict[str, np.ndarray]:
        """Read one expert's 9 tensors, each via a single os.pread."""
        out = {}
        for proj in PROJS:
            for part in PARTS:
                e = self.entries[layer][proj][part]
                buf = os.pread(self._fd(e.file_path), e.bytes_per_expert_slice,
                               e.expert_offset(expert_id))
                assert len(buf) == e.bytes_per_expert_slice
                out[f"{proj}.{part}"] = np.frombuffer(buf, dtype=e.np_dtype) \
                                          .reshape(e.expert_shape)
        return out

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------- self-test --

def _ground_truth(entry: SlabEntry, tensor_name: str, expert_id: int) -> np.ndarray:
    """mx.load is lazy: slice one expert, eval only the slice, raw-bit compare."""
    import mlx.core as mx
    t = mx.load(entry.file_path)[tensor_name][expert_id]
    if entry.dtype == "BF16":
        t = t.view(mx.uint16)
    mx.eval(t)
    return np.array(t)


def selftest(model_ref: str, n_pairs: int = 3, n_lat: int = 100, seed: int = 17):
    rng = np.random.default_rng(seed)
    idx = SlabIndex.load(model_ref)
    prefix = ""
    # detect name prefix from any entry
    hdr, _ = _parse_header(Path(idx.entry(idx.moe_layers[0], "gate_proj", "weight").file_path))
    if any(k.startswith("language_model.") for k in hdr):
        prefix = "language_model."
    print(f"model_dir={idx.model_dir}")
    print(f"moe_layers={idx.n_moe_layers} (ids {idx.moe_layers[0]}..{idx.moe_layers[-1]}) "
          f"num_experts={idx.num_experts} bytes_per_expert={idx.bytes_per_expert} "
          f"({idx.bytes_per_expert/1024**2:.2f} MiB)")

    # --- correctness vs mlx ground truth
    pairs = [(int(rng.choice(idx.moe_layers)), int(rng.integers(idx.num_experts)))
             for _ in range(n_pairs)]
    for layer, exp in pairs:
        got = idx.read_expert(layer, exp)
        for proj in PROJS:
            for part in PARTS:
                e = idx.entry(layer, proj, part)
                name = f"{prefix}model.layers.{layer}.mlp.switch_mlp.{proj}.{part}"
                ref = _ground_truth(e, name, exp)
                assert got[f"{proj}.{part}"].shape == ref.shape, (layer, exp, proj, part)
                assert np.array_equal(got[f"{proj}.{part}"], ref), \
                    f"MISMATCH layer={layer} expert={exp} {proj}.{part}"
        print(f"PASS layer={layer:2d} expert={exp:3d}: all 9 parts np.array_equal")

    # --- latency: median of n_lat random single-expert reads
    for tag, nocache in (("page-cache", False), ("F_NOCACHE", True)):
        lat_idx = SlabIndex.load(model_ref, nocache=nocache)
        picks = [(int(rng.choice(lat_idx.moe_layers)),
                  int(rng.integers(lat_idx.num_experts))) for _ in range(n_lat)]
        lat_idx.read_expert(*picks[0])  # open fds outside the timed region
        ts = []
        for layer, exp in picks:
            t0 = time.perf_counter()
            lat_idx.read_expert(layer, exp)
            ts.append(time.perf_counter() - t0)
        lat_idx.close()
        med = float(np.median(ts))
        print(f"latency[{tag}]: median {med*1e3:.3f} ms / expert "
              f"({lat_idx.bytes_per_expert/med/1024**2:.0f} MB/s), "
              f"p90 {np.percentile(ts, 90)*1e3:.3f} ms, n={n_lat}")
    idx.close()
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="HF repo id or local snapshot dir")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--lat-n", type=int, default=100)
    a = ap.parse_args()
    if a.selftest:
        selftest(a.model, n_pairs=a.pairs, n_lat=a.lat_n)
    else:
        idx = SlabIndex.load(a.model)
        print(json.dumps({
            "model_dir": str(idx.model_dir),
            "n_moe_layers": idx.n_moe_layers,
            "num_experts": idx.num_experts,
            "bytes_per_expert": idx.bytes_per_expert,
        }, indent=2))
