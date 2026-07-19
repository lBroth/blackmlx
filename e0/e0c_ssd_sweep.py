#!/usr/bin/env python3
"""E0c — SSD read throughput under expert-streaming access patterns.

Phases:
  create : build the test file (random data, incompressible)
  sweep  : block-size x thread-count matrix of F_NOCACHE random preads
  soak   : sustained read at a fixed config with periodic logging

Design constraints from the E0 plan:
  - F_NOCACHE on every fd (bypass page cache; measures the device, not RAM)
  - random offsets across a file large enough to defeat SLC/controller caching
  - per-thread fd, os.pread (releases the GIL for the syscall)
  - GO >=7 GB/s sustained under GPU load; <5 GB/s rescales floors (slope, not cliff)
"""
import argparse, json, os, random, sys, threading, time

F_NOCACHE = 48
DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssd_testfile.bin")


def create(path, size_gb):
    chunk = 64 * 1024 * 1024
    buf = os.urandom(chunk)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    fcntl_nocache(fd)
    written, target = 0, size_gb * 1024**3
    t0 = time.perf_counter()
    while written < target:
        os.write(fd, buf)
        written += chunk
    os.fsync(fd)
    os.close(fd)
    dt = time.perf_counter() - t0
    print(f"created {written/1024**3:.0f} GB in {dt:.1f}s = {written/1024**3/dt:.2f} GB/s write")


def fcntl_nocache(fd):
    import fcntl
    fcntl.fcntl(fd, F_NOCACHE, 1)


def reader(path, bs, stop_evt, counter, idx):
    fd = os.open(path, os.O_RDONLY)
    fcntl_nocache(fd)
    fsize = os.fstat(fd).st_size
    nblocks = fsize // bs
    rng = random.Random(idx * 7919 + 13)
    local = 0
    while not stop_evt.is_set():
        off = rng.randrange(nblocks) * bs
        local += len(os.pread(fd, bs, off))
    counter[idx] = local
    os.close(fd)


def run_config(path, bs, nthreads, secs):
    stop = threading.Event()
    counter = [0] * nthreads
    threads = [threading.Thread(target=reader, args=(path, bs, stop, counter, i)) for i in range(nthreads)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    time.sleep(secs)
    stop.set()
    for t in threads:
        t.join()
    dt = time.perf_counter() - t0
    return sum(counter) / 1024**3 / dt


def sweep(path, secs, out_json):
    blocks = [2, 4, 8, 16, 22]
    threads = [1, 2, 4, 8, 16]
    results = {}
    print(f"{'MB/thr':>7}" + "".join(f"{t:>8}" for t in threads))
    for mb in blocks:
        row = []
        for nt in threads:
            gbs = run_config(path, mb * 1024 * 1024, nt, secs)
            row.append(gbs)
            results[f"{mb}MB_{nt}t"] = round(gbs, 2)
        print(f"{mb:>6}M" + "".join(f"{v:>8.2f}" for v in row))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=1)
    best = max(results, key=results.get)
    print(f"best: {best} = {results[best]} GB/s")


def soak(path, bs_mb, nthreads, minutes, out_json):
    bs = bs_mb * 1024 * 1024
    log = []
    t_end = time.time() + minutes * 60
    window = 15
    print(f"soak {bs_mb}MB x {nthreads}t for {minutes} min, {window}s windows")
    while time.time() < t_end:
        gbs = run_config(path, bs, nthreads, window)
        entry = {"t": round(time.time()), "gbs": round(gbs, 2)}
        log.append(entry)
        print(f"  {time.strftime('%H:%M:%S')}  {gbs:.2f} GB/s", flush=True)
    vals = [e["gbs"] for e in log]
    summary = {"config": f"{bs_mb}MB_{nthreads}t", "minutes": minutes,
               "min": min(vals), "max": max(vals),
               "mean": round(sum(vals) / len(vals), 2), "windows": log}
    if out_json:
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=1)
    print(f"soak done: mean {summary['mean']} min {summary['min']} max {summary['max']} GB/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["create", "sweep", "soak"])
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--size-gb", type=int, default=24)
    ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--bs-mb", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.phase == "create":
        create(a.file, a.size_gb)
    elif a.phase == "sweep":
        sweep(a.file, a.secs, a.out)
    else:
        soak(a.file, a.bs_mb, a.threads, a.minutes, a.out)
