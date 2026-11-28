#!/usr/bin/env python3
"""Paging benchmark against a running Road Data Studio server (read-only: GET requests only).

Simulates what index.html does per frame step: /api/frame + /api/image in parallel (awaited),
then /api/track-gaps fired without waiting (the old page did this on every step), every
`--interval` ms like a held arrow key. Prints per-step latency and track-gaps latency.

    python3 bench_paging.py --url http://127.0.0.1:8766 --package <pkg> [--start 600 --steps 30 --interval 120]

Before this change (edited 1800-frame package, 120 ms interval) the gaps requests piled up
(median ~18 s) and held the browser's 6 connections; after it they take a few ms.
For the in-browser number (real index.html in headless Chrome) see browser_bench.py.
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8766")
    ap.add_argument("--package", required=True)
    ap.add_argument("--start", type=int, default=600)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--interval", type=float, default=120, help="ms between steps")
    ap.add_argument("--no-gaps", action="store_true", help="do not fire /api/track-gaps per step")
    args = ap.parse_args()

    def get(path):
        t = time.perf_counter()
        with urllib.request.urlopen(args.url + path) as r:
            r.read()
        return (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    with urllib.request.urlopen(args.url + "/api/frames?package=" + quote(args.package)) as r:
        frames = [f["file"] for f in json.loads(r.read())["frames"]]
    print(f"/api/frames: {(time.perf_counter() - t) * 1000:.0f} ms ({len(frames)} frames)")
    pool = ThreadPoolExecutor(32)
    steps, gaps = [], []
    for f in frames[args.start:args.start + args.steps]:
        q = "package=" + quote(args.package) + "&file=" + quote(f)
        t = time.perf_counter()
        a, b = pool.submit(get, "/api/frame?" + q), pool.submit(get, "/api/image?" + q)
        a.result(), b.result()
        steps.append((time.perf_counter() - t) * 1000)
        if not args.no_gaps:
            gaps.append(pool.submit(get, "/api/track-gaps?" + q))
        time.sleep(args.interval / 1000)
    s = sorted(steps)
    print(f"step (frame+image) median {statistics.median(s):.0f} ms  p90 {s[int(len(s) * .9)]:.0f}  max {s[-1]:.0f}")
    if gaps:
        g = [x.result() for x in gaps]
        print(f"/api/track-gaps median {statistics.median(g):.0f} ms  max {max(g):.0f}")


if __name__ == "__main__":
    main()
