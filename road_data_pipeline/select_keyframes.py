"""Pick the keyframes a person labels for detector (YOLO) training.

Frames come at 30 fps, so neighbouring frames are near duplicates for a detector. A
keyframe is taken once the car has travelled DISTANCE metres or turned TURN degrees since
the last one (CAN speed and yaw rate integrated over time), so frames are dense at high
speed and in turns and sparse when the car is stopped. Limits: at least MIN_GAP frames
apart, at most MAX_GAP frames while moving and STOP_GAP frames while stopped. The first
frame of every package is a keyframe. Packages without CAN fall back to every FALLBACK
frames.

All frames stay in the dataset (the temporal model uses every frame); this only marks
which frames are labelled by hand and exported for detector training.

Output (sidecar, labels are never touched):
    <pose_dataset>/keyframes/<split>/<package>.json
        {"version", "params", "can": bool, "frames": n,
         "keyframes": {image name: reason}}     reason: start | distance | turn | max_gap | stopped | fallback
    <pose_dataset>/keyframes_summary.json

    python select_keyframes.py <pose_dataset> [--packages NAME ...] [--distance 4 --turn 3 ...] [--force]
    python select_keyframes.py <pose_dataset> --revert      # delete keyframes/ and the summary

Standard library only.
"""
import argparse
import json
from pathlib import Path
import shutil

import label_store as L

VERSION = 1
DEFAULTS = {"distance": 4.0, "turn": 3.0, "min_gap": 3, "max_gap": 30, "stop_gap": 150,
            "stop_speed": .5, "fallback": 10}
MAX_DT = .1  # s; a dropped-frame gap never counts as more than this


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def load_can(root, package):
    """{image name: vehicle_state + time} from the paired can_context jsonl, or {}."""
    audit = root / "recording_audit.json"
    if not audit.is_file():
        return {}
    for pair in read_json(audit).get("paired_batches", []):
        if pair.get("camera_package") == package and pair.get("can_context_jsonl"):
            path = root / "can_context" / Path(pair["can_context_jsonl"]).name
            rows = {}
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            if row.get("file"):
                                rows[row["file"]] = row
            return rows
    return {}


def select(names, can, p):
    """names in time order -> {name: reason}."""
    if not names:
        return {}
    if not can:
        return {n: "fallback" for i, n in enumerate(names) if i % p["fallback"] == 0}
    out = {names[0]: "start"}
    last, dist, turn, prev_t = 0, 0.0, 0.0, None
    for i, name in enumerate(names):
        row = can.get(name) or {}
        state = row.get("vehicle_state") or {}
        t = row.get("source_utc_ns") or L.frame_time_ns(name)
        dt = 0.0 if prev_t is None or t is None else min(max((t - prev_t) / 1e9, 0.0), MAX_DT)
        prev_t = t if t is not None else prev_t
        speed = float(state.get("vehicle_speed_mps") or 0.0)
        dist += speed * dt
        turn += abs(float(state.get("yaw_rate_degps") or 0.0)) * dt
        gap = i - last
        if i == 0 or gap < p["min_gap"]:
            continue
        stopped = speed < p["stop_speed"]
        reason = ("turn" if turn >= p["turn"] else "distance" if dist >= p["distance"] else
                  ("stopped" if stopped else "max_gap") if gap >= (p["stop_gap"] if stopped else p["max_gap"]) else None)
        if reason:
            out[name] = reason
            last, dist, turn = i, 0.0, 0.0
    return out


def run(pose, names=None, params=None, force=False, log=print):
    pose = Path(pose)
    p = {**DEFAULTS, **(params or {})}
    summary_path = pose / "keyframes_summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    if summary.get("params") != p:
        summary = {"params": p, "packages": {}}
    todo = [(n, s) for n, s, _ in L.packages(pose) if not names or n in names]
    for i, (name, split) in enumerate(todo, 1):
        frames = sorted(L.read_labels(L.label_path(pose, split, name)))
        out = pose / "keyframes" / split / f"{name}.json"
        if not force and out.is_file():
            try:
                old = read_json(out)
                if old.get("version") == VERSION and old.get("params") == p and old.get("frames") == len(frames):
                    log(f"[{i}/{len(todo)}] {name}: up to date")
                    summary["packages"].setdefault(name, {"frames": len(frames), "keyframes": len(old["keyframes"]),
                                                         "can": old["can"]})
                    continue
            except (OSError, ValueError, KeyError):
                pass
        can = load_can(pose.parent, name)
        keys = select(frames, can, p)
        write_json(out, {"version": VERSION, "package": name, "split": split, "params": p,
                         "can": bool(can), "frames": len(frames), "keyframes": keys})
        summary["packages"][name] = {"frames": len(frames), "keyframes": len(keys), "can": bool(can)}
        log(f"[{i}/{len(todo)}] {name}: {len(keys)} / {len(frames)} keyframes{'' if can else ' (no CAN, fixed stride)'}")
    pk = summary["packages"]
    summary["frames"] = sum(v["frames"] for v in pk.values())
    summary["keyframes"] = sum(v["keyframes"] for v in pk.values())
    write_json(summary_path, summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose_dataset", type=Path)
    ap.add_argument("--packages", nargs="*")
    for key, value in DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    if args.revert:
        shutil.rmtree(args.pose_dataset / "keyframes", ignore_errors=True)
        (args.pose_dataset / "keyframes_summary.json").unlink(missing_ok=True)
        return
    params = {k: getattr(args, k) for k in DEFAULTS}
    s = run(args.pose_dataset, args.packages, params, args.force)
    print(f"{s['keyframes']} / {s['frames']} frames are keyframes")


if __name__ == "__main__":
    main()
