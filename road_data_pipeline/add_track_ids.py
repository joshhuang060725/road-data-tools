"""Give every labelled object a per-package track ID (same physical object across frames).

Label-only: no model runs and labels/ is never modified. For each package the frames are
walked in time order and boxes are associated frame to frame inside class groups
(car+truck together, because the car/truck tag may flicker; person; sign; motorcycle).
Lane rows are matched separately using their polylines and get IDs in a separate range.

Association: each live track predicts its next box with a smoothed constant-velocity model
plus the ego yaw shift from CAN (when the package has CAN context): a yaw of dpsi radians
moves the whole scene about FOCAL_PX * dpsi pixels sideways. Greedy one-to-one matching on
IoU (>= .25), then a centre-distance pass for small / fast boxes. A track survives MAX_AGE
frames without a match, so short gaps and occlusions keep the ID.

Output (sidecar, does not touch labels):
    <pose_dataset>/tracks/<split>/<package>.json
        {"version", "labels_sha1", "frames": {stem: [tid | null per label row]},
         "tracks": {tid: {"classes": {cls: n}, "cls": majority, "first", "last", "n"}}}
    <pose_dataset>/tracks_summary.json

Re-running only recomputes packages whose labels changed (labels_sha1). Run it after every
step that edits labels (add_vehicle_types, add_missing_persons).

    python add_track_ids.py <pose_dataset> [--packages NAME ...] [--force | --upgrade-lanes]
    python add_track_ids.py <pose_dataset> --revert      # delete tracks/ and the summary

Reads both the packed label_store layout and the legacy one-.txt-per-frame layout.
Standard library only.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import label_store as L

# The viewer and pipeline are sibling directories in Road Data Tools.
sys.path.append(str(Path(__file__).resolve().parent.parent / "road_data_viewer"))
from lane_geometry import LANE_CLASS, LANE_ID_START, lane_distance, lane_profile

VERSION = 2
GROUP = {0: "vehicle", 4: "vehicle", 1: "person", 3: "sign", 5: "motorcycle"}
IMG_W, IMG_H = 1280, 720  # reference space only (frames are 1920x1080, same aspect): IoU and relative distances are scale-free, FOCAL_PX is in the same 1280-wide space
FOCAL_PX = 1208.7      # sensing_front calibration; a left (positive) yaw moves the scene by -FOCAL_PX*dpsi (measured: -0.94..-1.01)
MIN_IOU = .25
MAX_AGE = 15           # frames (0.5 s at 30 fps)
VEL_KEEP = .6          # velocity smoothing
LANE_MAX_AGE = 7      # preserve short interruptions without joining distant segments


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def read_rows(lines):
    """[(cls, (x1, y1, x2, y2) in pixels)] per label line, in file order."""
    rows = []
    for line in lines:
        v = line.split()
        if len(v) < 5:
            rows.append((None, None))
            continue
        cx, cy, w, h = (float(x) for x in v[1:5])
        rows.append((int(v[0]), ((cx - w / 2) * IMG_W, (cy - h / 2) * IMG_H,
                                 (cx + w / 2) * IMG_W, (cy + h / 2) * IMG_H)))
    return rows


class Track:
    __slots__ = ("tid", "box", "vel", "last", "classes", "first", "n")

    def __init__(self, tid, box, frame, cls):
        self.tid, self.box, self.vel = tid, box, (0.0, 0.0, 0.0, 0.0)
        self.first = self.last = frame
        self.classes = Counter({cls: 1})
        self.n = 1

    def predict(self, frame, ego_dx):
        gap = frame - self.last
        return tuple(b + v * gap + (ego_dx if k % 2 == 0 else 0.0)
                     for k, (b, v) in enumerate(zip(self.box, self.vel)))

    def update(self, box, frame, cls, ego_dx):
        gap = max(1, frame - self.last)
        step = [(n - o - (ego_dx if k % 2 == 0 else 0.0)) / gap
                for k, (n, o) in enumerate(zip(box, self.box))]
        self.vel = tuple(VEL_KEEP * v + (1 - VEL_KEEP) * s for v, s in zip(self.vel, step))
        self.box, self.last = box, frame
        self.classes[cls] += 1
        self.n += 1


def associate(tracks, dets, frame, ego_dx):
    """Greedy one-to-one matching; returns {det_index: track}."""
    preds = {id(t): t.predict(frame, ego_dx) for t in tracks}
    pairs = []
    for t in tracks:
        p = preds[id(t)]
        for j, (_, box) in enumerate(dets):
            score = iou(p, box)
            if score >= MIN_IOU:
                pairs.append((score, j, t))
    pairs.sort(key=lambda x: -x[0])
    matched, used = {}, set()
    for _, j, t in pairs:
        if j in matched or id(t) in used:
            continue
        matched[j] = t
        used.add(id(t))
    # small or fast boxes: centre distance relative to box size, similar size
    pairs = []
    for t in tracks:
        if id(t) in used:
            continue
        p = preds[id(t)]
        pc, ps = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2), max(p[2] - p[0], p[3] - p[1])
        for j, (_, box) in enumerate(dets):
            if j in matched:
                continue
            bs = max(box[2] - box[0], box[3] - box[1])
            if not (.5 <= bs / max(ps, 1e-6) <= 2):
                continue
            d = ((pc[0] - (box[0] + box[2]) / 2) ** 2 + (pc[1] - (box[1] + box[3]) / 2) ** 2) ** .5
            if d <= .6 * max(ps, bs):
                pairs.append((d / max(ps, bs), j, t))
    pairs.sort(key=lambda x: x[0])
    for _, j, t in pairs:
        if j in matched or id(t) in used:
            continue
        matched[j] = t
        used.add(id(t))
    return matched


def yaw_steps(stems, can_rows):
    """Per-frame yaw change (radians) since the previous frame, from CAN yaw rate."""
    out = [0.0] * len(stems)
    prev_t = None
    for i, stem in enumerate(stems):
        row = can_rows.get(stem)
        if not row:
            prev_t = None
            continue
        t = row.get("source_utc_ns")
        rate = (row.get("vehicle_state") or {}).get("yaw_rate_radps")
        if prev_t is not None and t and rate is not None:
            dt = (t - prev_t) / 1e9
            if 0 < dt < .5:
                out[i] = rate * dt
        prev_t = t
    return out


def track_package(labels, can_rows, yaw_sign=-1.0):
    """labels: {stem: [YOLO lines]} in time order."""
    stems = list(labels)
    dyaw = yaw_steps(stems, can_rows) if can_rows else [0.0] * len(stems)
    live = {g: [] for g in dict.fromkeys(GROUP.values())}  # fixed order -> deterministic IDs
    all_tracks, frames, next_id = [], {}, 1
    for i, stem in enumerate(stems):
        rows = read_rows(labels[stem])
        ids = [None] * len(rows)
        ego_dx = yaw_sign * FOCAL_PX * dyaw[i]
        for group, tracks in live.items():
            tracks[:] = [t for t in tracks if i - t.last <= MAX_AGE]
            dets = [(k, box) for k, (cls, box) in enumerate(rows) if GROUP.get(cls) == group]
            if not dets:
                continue
            matched = associate(tracks, dets, i, ego_dx)
            for j, (k, box) in enumerate(dets):
                t = matched.get(j)
                if t is None:
                    t = Track(next_id, box, i, rows[k][0])
                    next_id += 1
                    tracks.append(t)
                    all_tracks.append(t)
                else:
                    t.update(box, i, rows[k][0], ego_dx)
                ids[k] = t.tid
        frames[stem] = ids
    tracks = {str(t.tid): {"classes": {str(c): n for c, n in t.classes.items()},
                           "cls": t.classes.most_common(1)[0][0],
                           "first": t.first, "last": t.last, "n": t.n} for t in all_tracks}
    add_lane_tracks(labels, can_rows, frames, tracks, yaw_sign)
    return frames, tracks


def add_lane_tracks(labels, can_rows, frames, tracks, yaw_sign=-1.0):
    """Add lane IDs to existing row IDs, preserving every other association."""
    stems = list(labels)
    dyaw = yaw_steps(stems, can_rows)
    next_id = LANE_ID_START
    live = {}
    yaw_x = 0.0
    for i, stem in enumerate(stems):
        yaw_x += yaw_sign * FOCAL_PX / IMG_W * dyaw[i]
        live = {tid: state for tid, state in live.items() if i - state[0] <= LANE_MAX_AGE}
        lanes = {}
        for k, row in enumerate(labels[stem]):
            fields = row.split()
            if len(fields) >= 50 and fields[0] == str(LANE_CLASS):
                points = [tuple(map(float, fields[p:p + 3])) for p in range(5, 50, 3)]
                profile = lane_profile(points)
                if profile:
                    lanes[k] = profile
        pairs = []
        for tid, (last, prev, prev_yaw) in live.items():
            for k, profile in lanes.items():
                distance = lane_distance(prev, profile, yaw_x - prev_yaw)
                if distance is not None:
                    pairs.append((distance + .045 * (i - last - 1), tid, k))
        matched, used = {}, set()
        for _, tid, k in sorted(pairs):
            if k not in matched and tid not in used:
                matched[k] = tid
                used.add(tid)
        for k, profile in lanes.items():
            tid = matched.get(k)
            if tid is None:
                tid, next_id = next_id, next_id + 1
                tracks[str(tid)] = {"classes": {str(LANE_CLASS): 0}, "cls": LANE_CLASS,
                                    "first": i, "last": i, "n": 0}
            t = tracks[str(tid)]
            t["last"], t["n"] = i, t["n"] + 1
            t["classes"][str(LANE_CLASS)] += 1
            frames[stem][k] = tid
            live[tid] = (i, profile, yaw_x)


def load_labels(pose, name, split):
    """{stem: [lines]} sorted by image name: packed label_store file, or the legacy
    one-.txt-per-frame layout (pose_dataset/images + labels/<split>/<package>/)."""
    packed = L.label_path(pose, split, name)
    if packed.is_file():
        return {Path(img).stem: rows for img, rows in sorted(L.read_labels(packed).items())}
    label_dir = pose / "labels" / split / name
    images = sorted(p for p in (pose / "images" / split / name).glob("*.jpg") if not p.name.startswith("._"))
    return {p.stem: ((label_dir / f"{p.stem}.txt").read_text(encoding="ascii").splitlines()
                     if (label_dir / f"{p.stem}.txt").is_file() else []) for p in images}


def labels_sha1(labels):
    h = hashlib.sha1()
    for stem, rows in labels.items():
        h.update(f"# {stem}\n".encode())
        h.update("".join(r.strip() + "\n" for r in rows if r.strip()).encode())
    return h.hexdigest()


def load_can(root, package):
    audit = root / "recording_audit.json"
    if not audit.is_file():
        return {}
    for pair in read_json(audit).get("paired_batches", []):
        if pair.get("camera_package") == package and pair.get("can_context_jsonl"):
            path = root / "can_context" / Path(pair["can_context_jsonl"]).name
            if not path.is_file():
                return {}
            rows = {}
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("file"):
                            rows[Path(row["file"]).stem] = row
            return rows
    return {}


def packages_of(pose):
    for name, split, _ in L.packages(pose):
        yield name, split


def run(pose, names=None, force=False, log=print, upgrade_only=False):
    root = pose.parent
    summary_path = pose / "tracks_summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {"packages": {}}
    todo = [(n, s) for n, s in packages_of(pose) if not names or n in names]
    for i, (name, split) in enumerate(todo, 1):
        labels = load_labels(pose, name, split)
        stems = list(labels)
        out = pose / "tracks" / split / f"{name}.json"
        sha = labels_sha1(labels)
        old = None
        if not force and out.is_file():
            try:
                old = read_json(out)
                if old.get("labels_sha1") == sha and old.get("version") == VERSION:
                    log(f"[{i}/{len(todo)}] {name}: up to date")
                    continue
            except (OSError, ValueError):
                old = None
        compatible = (old and old.get("version") == 1 and old.get("labels_sha1") == sha and
                      old["frames"].keys() == labels.keys() and
                      all(len(old["frames"][stem]) == len(labels[stem]) for stem in stems))
        if upgrade_only and not compatible:
            log(f"[{i}/{len(todo)}] {name}: skipped (no compatible v1 sidecar)")
            continue
        can = load_can(root, name)
        if compatible:
            frames, tracks = old["frames"], old["tracks"]
            add_lane_tracks(labels, can, frames, tracks)
        else:
            frames, tracks = track_package(labels, can)
        write_json(out, {"version": VERSION, "package": name, "split": split, "labels_sha1": sha,
                         "can": bool(can), "frames": frames, "tracks": tracks})
        lengths = sorted(t["n"] for t in tracks.values())
        flicker = sum(1 for t in tracks.values() if len(t["classes"]) > 1)
        summary["packages"][name] = {"tracks": len(tracks), "frames": len(stems), "can": bool(can),
                                     "median_len": lengths[len(lengths) // 2] if lengths else 0,
                                     "class_flicker_tracks": flicker,
                                     "lane_tracks": sum(t["cls"] == LANE_CLASS for t in tracks.values())}
        write_json(summary_path, summary)
        log(f"[{i}/{len(todo)}] {name}: {len(tracks)} tracks, median length "
            f"{summary['packages'][name]['median_len']}, class flicker {flicker}, can={bool(can)}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose_dataset", type=Path)
    ap.add_argument("--packages", nargs="*")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="recompute even if labels are unchanged")
    mode.add_argument("--upgrade-lanes", action="store_true",
                      help="add lane IDs to compatible existing v1 sidecars without reassigning other IDs")
    ap.add_argument("--revert", action="store_true", help="delete tracks/ and tracks_summary.json")
    args = ap.parse_args()
    pose = args.pose_dataset.expanduser().resolve()
    if not (pose / "labels").is_dir():
        sys.exit(f"Not a pose dataset: {pose}")
    if args.revert:
        shutil.rmtree(pose / "tracks", ignore_errors=True)
        (pose / "tracks_summary.json").unlink(missing_ok=True)
        print("removed tracks/")
        return
    run(pose, set(args.packages) if args.packages else None, args.force, upgrade_only=args.upgrade_lanes)


if __name__ == "__main__":
    main()
