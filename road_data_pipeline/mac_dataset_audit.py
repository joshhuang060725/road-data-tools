"""Pair recorder v3 camera/CAN packages and summarize frame-time CAN context."""
from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    args = parser.parse_args()
    camera_root = args.source / "compress"
    can_root = args.source / "can_staging"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    camera, can = {}, {}
    ignored = []
    for path in sorted(camera_root.iterdir()):
        if not path.is_dir():
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            ignored.append({"kind": "camera", "package": path.name, "reason": "manifest_missing"})
            continue
        try:
            manifest = read_json(manifest_path)
        except (json.JSONDecodeError, OSError) as exc:
            ignored.append({"kind": "camera", "package": path.name,
                            "reason": "manifest_invalid", "detail": str(exc)})
            continue
        if manifest.get("status") != "complete" or path.name.endswith(".inprogress"):
            ignored.append({"kind": "camera", "package": path.name, "reason": "incomplete"})
            continue
        if manifest.get("format_version") != 3 or manifest.get("source") != "camera":
            ignored.append({"kind": "camera", "package": path.name, "reason": "unsupported_manifest"})
            continue
        minute_key = path.name.split("_camera_", 1)[0]
        camera[(minute_key, manifest["batch_id"])] = path
    for path in sorted(can_root.iterdir()):
        if not path.is_dir():
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            ignored.append({"kind": "can", "package": path.name, "reason": "manifest_missing"})
            continue
        try:
            manifest = read_json(manifest_path)
        except (json.JSONDecodeError, OSError) as exc:
            ignored.append({"kind": "can", "package": path.name,
                            "reason": "manifest_invalid", "detail": str(exc)})
            continue
        if manifest.get("status") != "complete" or path.name.endswith(".inprogress"):
            ignored.append({"kind": "can", "package": path.name, "reason": "incomplete"})
            continue
        if manifest.get("format_version") != 3 or manifest.get("source") != "can":
            ignored.append({"kind": "can", "package": path.name, "reason": "unsupported_manifest"})
            continue
        minute_key = path.name.split("_can_", 1)[0]
        can[(minute_key, manifest["batch_id"])] = path

    pairs, unpaired_camera, unpaired_can = [], [], []
    for pair_key, camera_path in sorted(camera.items()):
        minute_key, batch_id = pair_key
        can_path = can.get(pair_key)
        if can_path is None:
            unpaired_camera.append({"batch_id": batch_id, "package": camera_path.name})
            continue
        cmanifest, mmanifest = read_json(camera_path / "manifest.json"), read_json(can_path / "manifest.json")
        can_rows = list(rows(can_path / "can_30hz.jsonl"))
        can_times = [int(r["time_utc_ns"]) for r in can_rows]
        linked, gaps, abs_deltas, speeds = 0, 0, [], []
        timeline = out / "can_context" / f"{minute_key}_{batch_id}.jsonl"
        timeline.parent.mkdir(parents=True, exist_ok=True)
        with (camera_path / "frames.jsonl").open(encoding="utf-8") as frames, timeline.open("w", encoding="utf-8") as target:
            for line in frames:
                if not line.strip():
                    continue
                frame = json.loads(line)
                t = int(frame["source_utc_ns"])
                i = bisect.bisect_left(can_times, t)
                candidates = [j for j in (i-1, i) if 0 <= j < len(can_rows)]
                if not candidates:
                    continue
                near = min(candidates, key=lambda j: abs(can_times[j]-t))
                delta = can_times[near] - t
                row = can_rows[near]
                state = row.get("vehicle_state", {})
                speed = state.get("vehicle_speed_kph_raw")
                if speed is not None:
                    speeds.append(float(speed))
                abs_deltas.append(abs(delta) / 1e6)
                linked += 1
                gaps += abs(delta) > args.max_gap_ms * 1e6
                target.write(json.dumps({"file": frame.get("file"), "source_utc_ns": t,
                                         "can_time_utc_ns": can_times[near], "delta_ms": delta/1e6,
                                         "vehicle_state": state, "signal_age_ms": row.get("signal_age_ms", {})},
                                        ensure_ascii=False) + "\n")
        pairs.append({"batch_id": batch_id, "camera_package": camera_path.name,
                      "can_package": can_path.name, "camera_frames_manifest": cmanifest.get("frames"),
                      "can_rows_manifest": mmanifest.get("files", {}).get("can_30hz.jsonl", {}).get("rows"),
                      "camera_frames_linked": linked, "abs_sync_delta_ms_p50": sorted(abs_deltas)[len(abs_deltas)//2] if abs_deltas else None,
                      "abs_sync_delta_ms_max": max(abs_deltas) if abs_deltas else None,
                      "over_gap_threshold": gaps, "speed_min_kph": min(speeds) if speeds else None,
                      "speed_max_kph": max(speeds) if speeds else None,
                      "can_context_jsonl": str(timeline)})
    for pair_key, can_path in sorted(can.items()):
        minute_key, batch_id = pair_key
        if pair_key not in camera:
            unpaired_can.append({"batch_id": batch_id, "package": can_path.name})
    report = {"source": str(args.source), "max_sync_gap_ms": args.max_gap_ms,
              "complete_camera_batches": len(camera), "complete_can_batches": len(can),
              "paired_batches": pairs, "unpaired_camera": unpaired_camera,
              "unpaired_can": unpaired_can, "ignored": ignored}
    (out / "recording_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"paired": len(pairs), "unpaired_camera": len(unpaired_camera),
                      "unpaired_can": len(unpaired_can), "ignored": len(ignored)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
