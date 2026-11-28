#!/usr/bin/env python3
"""Regression test: N concurrent cold gap_candidates() / track_report() calls must build the
track report once and read the packed labels once (single-flight caches), and agree with a sequential cold run. Read-only.

    python3 test_concurrency.py --root <dataset_finish or test root> --package <pkg> [--threads 8]

Exit code 1 when the report was built more than once or results differ.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_viewer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    ref = run_viewer.Viewer(args.root)  # sequential cold reference
    imgs = ref.images(ref.package_paths(args.package))
    files = [imgs[(len(imgs) * k) // args.threads].name for k in range(args.threads)]
    want_report = json.dumps(ref.track_report(args.package), sort_keys=True)
    want_gaps = [ref.gap_candidates(args.package, f) for f in files]

    v = run_viewer.Viewer(args.root)
    builds, orig = [0], v._build_report
    reads, read_packed = [0], run_viewer.read_packed

    def slow_read(path):  # widen the race window like a cold exFAT read; must happen once
        reads[0] += 1
        time.sleep(.05)
        return read_packed(path)
    run_viewer.read_packed = slow_read

    def counted(rows):
        builds[0] += 1
        return orig(rows)
    v._build_report = counted
    out, barrier = [None] * args.threads, threading.Barrier(args.threads)

    def work(k):
        barrier.wait()
        out[k] = v.gap_candidates(args.package, files[k])
    threads = [threading.Thread(target=work, args=(k,)) for k in range(args.threads)]
    t = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    ms = (time.perf_counter() - t) * 1000
    same = out == want_gaps and json.dumps(v.track_report(args.package), sort_keys=True) == want_report
    print(f"{args.threads} concurrent cold gap_candidates: report_builds={builds[0]} packed_reads={reads[0]} "
          f"{ms:.0f} ms, results match sequential: {same}")
    sys.exit(0 if builds[0] == 1 and reads[0] == 1 and same else 1)


if __name__ == "__main__":
    main()
