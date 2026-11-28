#!/usr/bin/env python3
"""Regression test: parsed caches of the ID ledger (_track_ids) and track overrides
(_track_overrides) must notice rewrites that keep the mtime (coarse exFAT timestamps).

Builds a temp root (pose_dataset symlinked read-only from --root, the package's web_edits
copied), warms a Viewer, then rewrites the files and pins the old mtime with os.utime:
  1. ledger rewritten externally, different size, same mtime
  2. overrides rewritten externally, different size, same mtime
  3. overrides written by the viewer itself twice, SAME size, same mtime (write_gen path)
After each step the warm Viewer must agree with a cold one (ledger, overrides, track IDs of
the touched frames, track report). Never writes under --root.

    python3 test_stamp_cache.py --root <dataset_finish> --package <pkg with a ledger>
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_viewer  # noqa: E402


def make_root(src: Path, pkg: str):
    tmp = Path(tempfile.mkdtemp(prefix="rds-stamp-"))
    assert not str(tmp.resolve()).startswith("/Volumes"), tmp
    (tmp / "pose_dataset").symlink_to(src / "pose_dataset")
    if (src / "can_context").is_dir():
        (tmp / "can_context").symlink_to(src / "can_context")
    if (src / "recording_audit.json").is_file():
        shutil.copy(src / "recording_audit.json", tmp)
    split = run_viewer.Viewer(src).package_paths(pkg)["split"]
    edits = src / "web_edits"
    for rel in (f"{split}/{pkg}",):
        if (edits / rel).is_dir():
            shutil.copytree(edits / rel, tmp / "web_edits" / rel, ignore=shutil.ignore_patterns("._*"))
    for sub in ("_track_ids", "_track_overrides", "_track_undo"):
        f = edits / sub / f"{pkg}.json"
        (tmp / "web_edits" / sub).mkdir(parents=True, exist_ok=True)
        if f.is_file():
            shutil.copy(f, tmp / "web_edits" / sub)
    return tmp


def rewrite_pinned(path: Path, text: str):
    st = path.stat()
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert path.stat().st_mtime_ns == st.st_mtime_ns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--package", required=True)
    args = ap.parse_args()
    pkg, root = args.package, make_root(args.root.resolve(), args.package)
    failures = []
    try:
        warm = run_viewer.Viewer(root)
        imgs = warm.images(warm.package_paths(pkg))

        def agree(label, stems):
            cold = run_viewer.Viewer(root)
            dump = lambda x: json.dumps(x, sort_keys=True)
            checks = {
                "ledger": dump(warm.ledger(pkg)) == dump(cold.ledger(pkg)),
                "overrides": warm.track_overrides(pkg) == cold.track_overrides(pkg),
                "track_ids": all(warm.frame_track_ids(pkg, s + ".jpg", *warm.current_objects(pkg, s + ".jpg")) ==
                                 cold.frame_track_ids(pkg, s + ".jpg", *cold.current_objects(pkg, s + ".jpg"))
                                 for s in stems),
                "report": dump(warm.track_report(pkg)) == dump(cold.track_report(pkg)),
            }
            ok = all(checks.values())
            print(f"{label}: {'OK' if ok else 'STALE ' + str({k: v for k, v in checks.items() if not v})}")
            if not ok:
                failures.append(label)

        # 1. ledger: external rewrite, different size, same mtime (Codex: 1000000000 -> 999999)
        lpath = warm.ledger_path(pkg)
        if not lpath.is_file():
            sys.exit("package has no ID ledger (web_edits/_track_ids); pick one that has")
        data = json.loads(lpath.read_text(encoding="utf-8"))
        stem = next(s for s, e in data["frames"].items() if any(t is not None for t in e["ids"]))
        j = next(i for i, t in enumerate(data["frames"][stem]["ids"]) if t is not None)
        data["frames"][stem]["ids"][j] = 1000000000
        lpath.write_text(json.dumps(data), encoding="utf-8")
        warm.ledger(pkg), warm.tracks(pkg), warm.track_report(pkg)  # warm every cache
        data["frames"][stem]["ids"][j] = 999999
        rewrite_pinned(lpath, json.dumps(data))
        agree("1 ledger rewritten externally (size changed, mtime pinned)", [stem])

        # 2. overrides: external rewrite, different size, same mtime
        k = len(imgs) // 2
        ids = [t for t in warm.frame_track_ids(pkg, imgs[k].name, *warm.current_objects(pkg, imgs[k].name)) if t is not None]
        tid = ids[0]
        opath = warm.overrides_path(pkg)
        base = warm.track_overrides(pkg)
        ov = {**base, "splits": base["splits"] + [{"tid": tid, "from": k, "new": 900000}]}
        warm.write_overrides(pkg, ov)
        warm.tracks(pkg), warm.track_report(pkg)
        ov2 = {**base, "splits": base["splits"] + [{"tid": tid, "from": k, "new": 1900000000}]}
        rewrite_pinned(opath, json.dumps(ov2, ensure_ascii=False, indent=1))
        agree("2 overrides rewritten externally (size changed, mtime pinned)", [imgs[k].stem, imgs[k + 1].stem])

        # 3. overrides written by the viewer twice: same size, mtime pinned to the first write
        warm.write_overrides(pkg, {**base, "splits": base["splits"] + [{"tid": tid, "from": k, "new": 900001}]})
        warm.tracks(pkg), warm.track_report(pkg)
        st = opath.stat()
        warm.write_overrides(pkg, {**base, "splits": base["splits"] + [{"tid": tid, "from": k, "new": 900002}]})
        assert opath.stat().st_size == st.st_size
        os.utime(opath, ns=(st.st_atime_ns, st.st_mtime_ns))
        agree("3 overrides written in-process (same size, mtime pinned)", [imgs[k].stem, imgs[k + 1].stem])
    finally:
        for link in ("pose_dataset", "can_context"):  # drop the links first: never touch --root
            if (root / link).is_symlink():
                (root / link).unlink()
        shutil.rmtree(root, ignore_errors=True)
    print("RESULT", "FAIL " + str(failures) if failures else "PASS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
