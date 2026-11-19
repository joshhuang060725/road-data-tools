"""Map YOLO-pose labels to road-plane 3D positions with the calibrated camera.

Per package writes world/<split>/<package>.jsonl (one line per frame) with, for
each label row (same order as the .txt):
  car          footprint corners, centre, yaw, width/length, height, distance
  person       ground point (ankles, else box bottom), stature from box top
  roadlane     polyline on the road
  traffic_sign not on the road plane; only the bearing angle is given
  truck        (class 4) ground point from the box bottom; the car template does not fit trucks
  motorcycle   (class 5) ground point from the box bottom
Each frame carries the per-frame camera pitch correction used (frame_pitch.py):
  pitch_offset_deg, pitch_source in {lanes, can, static}.
World frame: x right, y up, z forward, metres, origin on the road under the camera.
Objects that sit at/above the horizon or beyond the valid range get a status
instead of clamped coordinates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import camera_model
import car_rigid
import frame_pitch
import label_store

ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = ROOT / "calibration" / "sensing_front.json"
FORMAT_VERSION = 5  # 5: packed labels (label_store)


def r3(v):
    return [round(float(x), 3) for x in v]


def parse(line, w, h):
    v = np.array(line.split(), float)
    pts = v[5:].reshape(17, 3).copy()
    pts[:, 0] *= w
    pts[:, 1] *= h
    cx, cy, bw, bh = v[1:5]
    box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return int(v[0]), box, pts


def car(cam, box, pts):
    """Placeholder; cars are fitted together per package with the rigid template (fit_cars)."""
    if (pts[:12, 2] > 0).sum() < 6:
        return {"status": "missing_points"}
    return {"status": "pending"}


def fit_cars(cam, template, pending):
    """pending: list of (obj, box, pts, pitch_offset_deg) -> fills obj with the rigid-template 3D pose."""
    if not pending:
        return
    kps = np.array([p[:12, :2] for _, _, p, _ in pending])
    vis = np.array([p[:12, 2] > 0 for _, _, p, _ in pending])
    boxes = np.array([b for _, b, _, _ in pending])
    offsets = np.array([d for *_, d in pending])
    pose, tp, res, world = car_rigid.fit(cam, template, kps, vis, boxes, pitch_offsets_deg=offsets)
    T = tp.numpy()
    for (obj, box, _, _), (x, z, yaw, log_s), r, w in zip(pending, pose, res, world, strict=True):
        s = float(np.exp(log_s))
        rel = r / max(box[3] - box[1], 8)
        footprint = w[[0, 1, 3, 2]][:, [0, 2]]  # bottom layer: right-front, left-front, left-rear, right-rear
        in_range = cam.z_min <= z <= cam.z_max
        obj.update({"status": "ok" if in_range and (rel < 0.12 or r < 12) else "out_of_range" if not in_range else "poor_fit",
                    "centre_xyz": r3([x, 0.0, z]),
                    "distance_m": round(float(np.hypot(x, z)), 3),
                    "yaw_deg": round(math.degrees(math.atan2(math.sin(yaw), math.cos(yaw))), 2),
                    "scale": round(s, 3),
                    "length_m": round(float(T[1, 2] - T[1, 3]) * s, 3),
                    "width_m": round(2 * car_rigid.HALF_WIDTH * s, 3),
                    "height_m": round(float(T[2, 1]) * s, 3),
                    "footprint_xz": [r3(q) for q in footprint],
                    "keypoints_xyz": [r3(q) for q in w],
                    "fit_residual_px": round(float(r), 2)})


def person(cam, box, pts):
    ankles = pts[[15, 16]]
    if (ankles[:, 2] > 0).all():
        foot, source = ankles[:, :2].mean(0), "ankles"
    else:
        foot, source = np.array([(box[0] + box[2]) / 2, box[3]]), "box_bottom"
    g, ok = cam.to_ground([foot])
    if not ok[0]:
        return {"status": "out_of_range", "ground_source": source}
    top = [(box[0] + box[2]) / 2, box[1]]
    stature = cam.height_above_ground([top], g)[0]
    return {"status": "ok", "ground_source": source,
            "centre_xyz": r3([g[0, 0], 0.0, g[0, 1]]),
            "distance_m": round(float(np.hypot(*g[0])), 3),
            "height_m": round(float(stature), 3)}


def lane(cam, box, pts):
    p = pts[pts[:, 2] > 0][:, :2]
    if len(p) < 2:
        return {"status": "missing_points"}
    g, ok = cam.to_ground(p)
    if ok.sum() < 2:
        return {"status": "out_of_range"}
    return {"status": "ok", "polyline_xz": [r3(q) for q in g[ok]]}


def sign(cam, box, pts):
    r = cam.rays([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]])[0]
    return {"status": "not_on_ground", "bearing_deg": round(math.degrees(math.atan2(r[0], r[2])), 2)}


def box_ground(cam, box, pts):
    """Vehicles without a usable shape model: nearest ground contact = box bottom centre."""
    g, ok = cam.to_ground([[(box[0] + box[2]) / 2, box[3]]])
    if not ok[0]:
        return {"status": "out_of_range", "ground_source": "box_bottom"}
    return {"status": "ok", "ground_source": "box_bottom",
            "centre_xyz": r3([g[0, 0], 0.0, g[0, 1]]),
            "distance_m": round(float(np.hypot(*g[0])), 3),
            "width_m": round(float(abs(np.diff(cam.to_ground([[box[0], box[3]], [box[2], box[3]]])[0][:, 0])[0])), 3)}


HANDLERS = (car, person, lane, sign, box_ground, box_ground)
NAMES = ("car", "person", "roadlane", "traffic_sign", "truck", "motorcycle")


_CAN_INDEX = {}


def can_accel(dataset_root, package, files):
    """Longitudinal acceleration per frame from <output>/can_context, or None."""
    out_root = dataset_root.parent
    if out_root not in _CAN_INDEX:
        audit = out_root / "recording_audit.json"
        pairs = json.loads(audit.read_text()).get("paired_batches", []) if audit.is_file() else []
        _CAN_INDEX[out_root] = {p["camera_package"]: Path(p["can_context_jsonl"]).name for p in pairs
                                if p.get("can_context_jsonl")}
    name = _CAN_INDEX[out_root].get(package)
    path = out_root / "can_context" / name if name else None
    if not path or not path.is_file():
        return None
    acc = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                acc[row.get("file")] = row.get("vehicle_state", {}).get("longitudinal_accel_mps2")
    return np.array([np.nan if acc.get(f) is None else acc[f] for f in files], float)


def _digest(path):
    import hashlib
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


def process(job):
    root, name, split, calibration = job
    pitch_slope = json.loads(Path(calibration).read_text()).get("refinement", {}).get("pitch_per_accel_deg_per_mps2", 0.0)
    marker = root / "world_reports" / f"{name}.json"
    path = label_store.label_path(root, split, name)
    base = camera_model.load(calibration)
    cam = None
    # Invalidate when labels are regenerated/edited or the calibration changes.
    stamp = {"version": FORMAT_VERSION, "labels_bytes": path.stat().st_size if path.is_file() else 0,
             "calibration_source": base.fingerprint() + "-" + _digest(Path(calibration)) + "-" + _digest(car_rigid.TEMPLATE_PATH),
             "labels_mtime_ns": path.stat().st_mtime_ns if path.is_file() else 0}
    if marker.exists():
        report = json.loads(marker.read_text())
        if all(report.get(k) == v for k, v in stamp.items()):
            return report
    counts, health = Counter(), {"car_width": [], "person_height": [], "lane_x8": []}
    template = car_rigid.load_template()
    # pass 1: parse labels, collect lane pixels per frame
    parsed = []
    images = label_store.image_dir(root, name)
    for file, lines in label_store.read_labels(path).items():
        if cam is None:  # one camera (and resolution) per package
            with Image.open(images / file) as im:
                w, h = im.size
            cam = base.scaled(w, h)
        parsed.append((file, [parse(line, w, h) for line in lines]))
    frames = []
    if cam is not None:
        lanes = [[p[p[:, 2] > 0][:, :2] for cls, _, p in rows if cls == 2 and (p[:, 2] > 0).sum() >= 5]
                 for _, rows in parsed]
        accel = can_accel(root, name, [f for f, _ in parsed])
        offsets, sources, pitch_stats = frame_pitch.combine(frame_pitch.raw_offsets(cam, lanes), accel, pitch_slope)
        # pass 2: per-frame camera
        pending = []
        for (file, rows), offset, source in zip(parsed, offsets, sources, strict=True):
            fcam = cam.with_pitch_offset(offset) if offset else cam
            objects = []
            for cls, box, pts in rows:
                obj = {"cls": NAMES[cls], **HANDLERS[cls](fcam, box, pts)}
                if obj["status"] == "pending":
                    pending.append((obj, box, pts, offset))
                objects.append(obj)
            counts[f"pitch_{source}"] += 1
            frames.append({"file": file, "pitch_offset_deg": round(float(offset), 3), "pitch_source": source,
                           "objects": objects})
        fit_cars(cam, template, pending)
    else:
        pitch_stats = {}
    out = root / "world" / split / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for frame in frames:
            for obj in frame["objects"]:
                counts[f"{obj['cls']}_{obj['status']}"] += 1
                if obj["status"] != "ok":
                    continue
                if obj["cls"] == "car" and 6 <= obj["distance_m"] < 25:
                    health["car_width"].append(obj["width_m"])
                elif obj["cls"] == "person" and obj["ground_source"] == "ankles":
                    health["person_height"].append(obj["height_m"])
                elif obj["cls"] == "roadlane":
                    poly = np.array(obj["polyline_xz"])
                    near = poly[(poly[:, 1] > 5) & (poly[:, 1] < 25)]
                    if len(near) >= 4 and np.ptp(near[:, 1]) > 5:
                        health["lane_x8"].append(float(np.polyval(np.polyfit(near[:, 1], near[:, 0], 1), 8.0)))
            stream.write(json.dumps(frame, ensure_ascii=False) + "\n")
    tmp.replace(out)
    report = {"package": name, "split": split, **stamp, "counts": dict(counts),
              "health": {k: [round(x, 3) for x in v] for k, v in health.items()}, "pitch": pitch_stats}
    marker.parent.mkdir(exist_ok=True)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(report), encoding="utf-8")
    tmp.replace(marker)
    return report


def summarize(reports, cam):
    counts = sum((Counter(r["counts"]) for r in reports), Counter())
    pool = {k: np.array([x for r in reports for x in r["health"][k]]) for k in ("car_width", "person_height", "lane_x8")}
    lanes = pool["lane_x8"]
    hist, edges = np.histogram(lanes, bins=np.arange(-8, 8.01, 0.5)) if len(lanes) else ([], [])
    pct = lambda a: [round(float(x), 3) for x in np.percentile(a, [25, 50, 75])] if len(a) else None
    pairs = np.array([pr for r in reports for pr in r.get("pitch", {}).get("pairs_smooth_lane_vs_accel", [])])
    pitch = {"frames_by_source": {k[6:]: v for k, v in counts.items() if k.startswith("pitch_")}}
    if len(pairs) > 30:
        slope, icpt = np.polyfit(pairs[:, 0], pairs[:, 1], 1)
        pitch.update({"lane_pitch_vs_accel_slope_deg_per_mps2": round(float(slope), 3),
                      "lane_pitch_vs_accel_corr": round(float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]), 3),
                      "lane_pitch_p5_50_95_deg": [round(float(x), 3) for x in np.percentile(pairs[:, 1], [5, 50, 95])]})
    return {"pitch": pitch, "camera": {k: (round(math.degrees(v), 3) if k in ("yaw", "pitch", "roll") else v)
                       for k, v in cam.__dict__.items()},
            "counts": dict(counts),
            "calibration_health": {
                "car_width_m_p25_50_75_at_6_25m": pct(pool["car_width"]),
                "person_height_m_p25_50_75": pct(pool["person_height"]),
                "ego_lane_edges_m": [round(float(np.median(lanes[(lanes > -3) & (lanes < -0.5)])), 3),
                                     round(float(np.median(lanes[(lanes > 0.5) & (lanes < 3)])), 3)]
                if len(lanes) else None,
                "lane_x_at_8m_histogram": {f"{e:+.1f}": int(c) for e, c in zip(edges, hist) if c}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plan = json.loads((args.dataset / "split_plan.json").read_text())
    jobs = [(args.dataset, name, split, args.calibration.resolve()) for name, split in plan.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(process, jobs))
    summary = summarize(reports, camera_model.load(args.calibration))
    (args.dataset / "world_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    health = dict(summary["calibration_health"])
    health.pop("lane_x_at_8m_histogram", None)
    print(json.dumps(health | {"pitch": summary["pitch"], "counts": summary["counts"]}, indent=1))


if __name__ == "__main__":
    main()
