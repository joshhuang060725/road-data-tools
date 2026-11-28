#!/usr/bin/env python3
"""Road Data Studio: local CVAT-style annotation server for the road pose dataset.

Standard library only. Original images/labels are read-only; edits go to
<root>/web_edits/<split>/<package>/<stem>.txt, job/review state to
<root>/web_edits/_jobs.json and <root>/web_edits/_review/<package>.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from lane_geometry import LANE_CLASS, LANE_ID_START, LANE_SPLIT_ID_START, lane_distance, lane_profile, x_at

APP_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = Path(os.environ.get("ROAD_PIPELINE_DIR", str(APP_DIR.parent / "road_data_pipeline")))
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
from label_store import (TRAINING_CLASS_MAP, TRAINING_CLASS_NAMES, export_training_row,
                         output_row, training_data_yaml)
CLASS_NAMES = ("car", "person", "roadlane", "traffic_sign", "truck", "motorcycle")
CLASS_POINTS = (14, 17, 15, 0, 14, 0)  # truck keeps the car cuboid points; motorcycle is box only
CAR_LIKE = (0, 4)
N_CLASSES = len(CLASS_NAMES)
# Cars and trucks share association rules. Lanes are compared by their curves.
TRACK_GROUP = {0: "vehicle", 4: "vehicle", 1: "person", 2: "lane", 3: "sign", 5: "motorcycle"}
JOB_STATES = ("new", "in_progress", "validation", "completed")
FRAME_STATES = ("", "done", "fix")
KEYPOINT_NAMES = {
    "car": ["bottom_front_1", "bottom_front_2", "bottom_rear_1", "bottom_rear_2",
            "middle_front_1", "middle_front_2", "middle_rear_1", "middle_rear_2",
            "top_front_1", "top_front_2", "top_rear_1", "top_rear_2",
            "rear_midpoint", "front_midpoint"],
    "person": ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
               "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
               "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"],
    "roadlane": [f"lane_{i + 1}" for i in range(15)],
    "traffic_sign": [],
}
KEYPOINT_NAMES["truck"] = KEYPOINT_NAMES["car"]
KEYPOINT_NAMES["motorcycle"] = []
SKELETONS = {
    "car": [[0, 1], [2, 3], [0, 2], [1, 3], [4, 5], [6, 7], [4, 6], [5, 7], [8, 9], [10, 11],
            [8, 10], [9, 11], [0, 4], [1, 5], [2, 6], [3, 7], [4, 8], [5, 9], [6, 10], [7, 11]],
    "person": [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11],
               [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]],
    "roadlane": [[k, k + 1] for k in range(14)],
    "traffic_sign": [],
}
SKELETONS["truck"] = SKELETONS["car"]
SKELETONS["motorcycle"] = []
STATE_LOCK = threading.Lock()
CALIBRATION = Path(os.environ.get("ROAD_CALIBRATION", str(PIPELINE_DIR / "calibration" / "sensing_front.json")))
CAMERA_FIELDS = ("width", "height", "f", "k", "height_m", "yaw", "pitch", "roll", "z_min", "z_max",
                 "car_bottom_height_m", "horizon_y")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path: Path, content: str, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".edit-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def file_stamp(path: Path):
    """(mtime_ns, size) or None when missing: cache key part (exFAT mtimes alone are coarse)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def jpeg_size(path: Path):
    """Return (width, height) of a JPEG using only the standard library."""
    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            return None
        while True:
            byte = stream.read(1)
            while byte and byte != b"\xff":
                byte = stream.read(1)
            while byte == b"\xff":
                byte = stream.read(1)
            if not byte:
                return None
            marker = byte[0]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            length_bytes = stream.read(2)
            if len(length_bytes) < 2:
                return None
            length = struct.unpack(">H", length_bytes)[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                data = stream.read(5)
                height, width = struct.unpack(">HH", data[1:5])
                return width, height
            stream.seek(length - 2, 1)


def parse_line(line: str):
    values = line.split()
    if len(values) != 56:
        return None
    try:
        cls = int(values[0])
        box = list(map(float, values[1:5]))
        points = [list(map(float, values[i:i + 3])) for i in range(5, 56, 3)]
    except ValueError:
        return None
    for p in points:
        p[2] = int(p[2])
    return {"class_id": cls, "box": box, "points": points}


def parse_label(path: Path):
    if not path.is_file():
        return []
    return parse_rows(path.read_text(encoding="ascii").splitlines())


def parse_rows(rows):
    return [obj for obj in map(parse_line, rows) if obj]


def read_packed(path: Path):
    """road_data_pipeline/label_store.py format: '# <image>' header + YOLO rows per frame.
    (Duplicated here, 10 lines, so the viewer stays a single standard-library file.)"""
    frames, current = {}, None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("# "):
            current = line[2:].strip()
            frames[current] = []
        elif line.strip() and current is not None:
            frames[current].append(line.strip())
    return frames


class RelabelWorker:
    """Optional resident teacher-inference child process (road_data_pipeline/relabel_worker.py).

    The viewer itself stays standard-library only: the worker runs under a
    separate interpreter that has torch/ultralytics/opencv. If none is found,
    the feature reports "unavailable" and the rest of the viewer is unaffected.
    """
    READY_TIMEOUT = 300
    REQUEST_TIMEOUT = 180

    def __init__(self, python=None, enabled=True, preload=False):
        self.script = PIPELINE_DIR / "relabel_worker.py"
        self.explicit = python or os.environ.get("ROAD_RELABEL_PYTHON")
        # models load only when asked (POST /api/relabel/start), not at viewer startup
        self.state = "idle" if enabled else "off"
        self.detail = "" if enabled else "disabled with --no-relabel"
        self.info = {}
        self.progress = None
        self.proc = None
        self.lines = None
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()
        self.next_id = 0
        if enabled and preload:
            self.start()

    def start(self):
        """Begin loading the models in the background (no-op if loading or ready)."""
        with self.start_lock:
            if self.state in ("idle", "unavailable"):
                self.state, self.detail = "loading", ""
                self.progress = {"step": 0, "total": 0, "label": "啟動 Python", "started": time.time()}
                threading.Thread(target=self._start, daemon=True).start()
        return self.status()

    def stop(self):
        """Unload: end the worker process so its memory (and GPU memory) is freed."""
        with self.start_lock:
            if self.state == "loading":
                raise ValueError("models are still loading")
            with self.lock:
                self.close()
                self.proc = self.lines = None
                if self.state != "off":
                    self.state, self.detail, self.progress, self.info = "idle", "", None, {}
        return self.status()

    def pythons(self):
        found, seen = [], set()
        for candidate in (self.explicit,
                          PIPELINE_DIR / ".venv" / "bin" / "python",
                          PIPELINE_DIR / ".venv" / "Scripts" / "python.exe",
                          r"D:\SummerLab\.venv-cuda\Scripts\python.exe",
                          sys.executable):
            if not candidate:
                continue
            path = Path(candidate)
            key = str(path)
            if key not in seen and path.is_file():
                seen.add(key)
                found.append(key)
        return found

    def status(self):
        progress = None
        if self.state == "loading" and self.progress:
            progress = {**self.progress, "elapsed": round(time.time() - self.progress["started"], 1)}
            progress.pop("started")
        return {"state": self.state, "detail": self.detail, "progress": progress,
                "device": self.info.get("device"), "python": self.info.get("python")}

    def _pump(self, stream, sink):
        for line in iter(stream.readline, ""):
            sink(line)
        sink(None)

    def _start(self):
        if not self.script.is_file():
            self.state, self.detail = "unavailable", f"worker script not found: {self.script}"
            return
        errors = []
        for python in self.pythons():
            try:
                proc = subprocess.Popen([python, str(self.script)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1, cwd=str(PIPELINE_DIR))
            except OSError as exc:
                errors.append(f"{python}: {exc}")
                continue
            lines = queue.Queue()
            threading.Thread(target=self._pump, args=(proc.stdout, lines.put), daemon=True).start()
            threading.Thread(target=self._pump, args=(proc.stderr, lambda l: l and print("[relabel]", l.rstrip(), file=sys.stderr)),
                             daemon=True).start()
            self.progress = {"step": 0, "total": 0, "label": f"啟動 {Path(python).name}", "started": time.time()}
            try:
                while True:
                    first = lines.get(timeout=self.READY_TIMEOUT)
                    hello = json.loads(first) if first else {"ready": False, "error": "exited during startup"}
                    if "progress" not in hello:
                        break
                    self.progress = {**hello["progress"], "started": self.progress["started"]}
            except (queue.Empty, json.JSONDecodeError) as exc:
                hello = {"ready": False, "error": f"no ready signal ({type(exc).__name__})"}
            if hello.get("ready"):
                self.proc, self.lines, self.info = proc, lines, hello
                self.state, self.detail = "ready", f"{hello.get('device')} · {python}"
                self.load_seconds = round(time.time() - self.progress["started"], 1)
                self.progress = None
                print(f"Relabel worker ready on {hello.get('device')} ({python})")
                return
            errors.append(f"{python}: {hello.get('error')}")
            proc.kill()
        self.state, self.progress = "unavailable", None
        self.detail = "; ".join(errors) or "no Python interpreter found"
        print("Relabel worker unavailable:", self.detail, file=sys.stderr)

    def request(self, payload):
        if self.state != "ready":
            if self.state == "idle":
                raise RuntimeError("relabel worker idle: 模型尚未載入，請先在「重新自動標註」按「載入模型」")
            raise RuntimeError(f"relabel worker {self.state}: {self.detail}")
        with self.lock:
            if self.proc.poll() is not None:
                self.state, self.detail = "unavailable", "worker exited"
                threading.Thread(target=self.start, daemon=True).start()
                raise RuntimeError("relabel worker exited; restarting")
            self.next_id += 1
            payload = {**payload, "id": self.next_id}
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            while True:
                try:
                    line = self.lines.get(timeout=self.REQUEST_TIMEOUT)
                except queue.Empty:
                    self.proc.kill()
                    self.state, self.detail = "unavailable", "worker timed out"
                    raise RuntimeError("relabel worker timed out")
                if line is None:
                    self.state, self.detail = "unavailable", "worker exited"
                    raise RuntimeError("relabel worker exited")
                reply = json.loads(line)
                if reply.get("id") == payload["id"]:
                    break
        if reply.get("error"):
            raise ValueError(reply["error"])
        return reply

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


# left-right mirror slot order (same as index.html FLIP_IDX): car/truck _1<->_2, person left<->right
FLIP_IDX = {0: [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13, 14, 15, 16],
            1: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]}
FLIP_IDX[4] = FLIP_IDX[0]
REVERSE_IDX = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 13, 12, 14, 15, 16]  # car/truck front<->rear
RETRACK_MIN_RUN = 3  # objects a chain/ID needs before re-track suggests a merge or fill
LEDGER_MIN_IOU = .3  # saved box -> edited box overlap that keeps a track ID (see Viewer.ledger)
TRACK_UNDO_DEPTH = 20  # track operations kept per package in web_edits/_track_undo/<package>.json
TRANSFER_MAX_BOX_ERR = .15  # structure transfer: skip frames whose fitted shape misses the box by > 15 % of its height
PT_MIN, PT_MAX = -0.5, 1.5  # keypoints may be edited off-image (up to half an image); see output_row
GAP_MAX = 10          # longest run of missing frames offered as interpolation candidates
GAP_MIN_TRACK = 5     # only tracks seen at least this often


def lane_key(obj):
    """Saved lane geometry independent of slot order, for explicit edited-lane IDs."""
    points = sorted((round(x, 7), round(y, 7), v) for x, y, v in obj["points"][:15] if v)
    return hashlib.sha256(repr(points).encode("ascii")).hexdigest()[:24]


def adjust_lane(obj, source_before, source_after):
    """Apply the source lane's lateral correction at shared image heights."""
    lo = max(source_before[0][0], source_after[0][0])
    hi = min(source_before[0][-1], source_after[0][-1])
    deltas = [x_at(source_after, y) - x_at(source_before, y) if v and lo <= y <= hi else 0.0
              for x, y, v in obj["points"]]
    # Large changes usually indicate a redraw or mismatched boundary.
    largest = max(map(abs, deltas))
    if not .0005 <= largest <= .035:
        return None
    points = [[min(1, max(0, x + delta)), y, v] if delta else [x, y, v]
              for (x, y, v), delta in zip(obj["points"], deltas)]
    if points == obj["points"]:
        return None
    xs, ys = zip(*[p[:2] for p in points if p[2]])
    x1, x2 = min(xs) - .004, max(xs) + .004
    y1, y2 = min(ys) - .004, max(ys) + .004
    return clip_box({**obj, "points": points,
                     "box": [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]})


def car_mid(obj):
    """Heading midpoints from the bottom corners: 12 = rear (2,3), 13 = front (0,1)."""
    if obj["class_id"] not in CAR_LIKE:
        return
    p = obj["points"]
    if all(p[k][2] > 0 for k in range(4)):
        p[12] = [(p[2][0] + p[3][0]) / 2, (p[2][1] + p[3][1]) / 2, 2]
        p[13] = [(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2, 2]
    else:
        p[12], p[13] = [0, 0, 0], [0, 0, 0]


def flip_object(obj):
    """Mirror points about the box's vertical centre line and swap left/right slots."""
    cx, _, bw, _ = obj["box"]
    total = (cx - bw / 2) + (cx + bw / 2)
    pts = [[min(PT_MAX, max(PT_MIN, total - p[0])), p[1], p[2]] if p[2] else [0, 0, 0] for p in obj["points"]]
    order = FLIP_IDX.get(obj["class_id"])
    obj["points"] = [pts[k] for k in order] if order else pts
    car_mid(obj)
    return obj


def reverse_object(obj):
    """Swap front and rear of a car/truck (heading was labelled the wrong way round)."""
    if obj["class_id"] in CAR_LIKE:
        obj["points"] = [obj["points"][k] for k in REVERSE_IDX]
        car_mid(obj)
    return obj


def heading_vec(obj):
    """Rear->front midpoint vector in 16:9 units, or None."""
    p = obj["points"]
    if obj["class_id"] not in CAR_LIKE or not (p[12][2] and p[13][2]):
        return None
    dx, dy = (p[13][0] - p[12][0]) * 16, (p[13][1] - p[12][1]) * 9
    size = obj["box"][2] * 16
    m = (dx * dx + dy * dy) ** .5
    return (dx / m, dy / m) if m >= .15 * size and m > 0 else None


def lerp_object(a, b, t):
    box = [a["box"][k] + (b["box"][k] - a["box"][k]) * t for k in range(4)]
    pts = []
    for pa, pb in zip(a["points"], b["points"]):
        if pa[2] and pb[2]:
            pts.append([pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t, 2 if pa[2] == pb[2] == 2 else 1])
        else:
            pts.append([0, 0, 0])
    obj = {"class_id": a["class_id"], "box": box, "points": pts}
    car_mid(obj)
    return clip_box(obj)


def clip_box(obj):
    """Clamp a box into the image (teacher labels can overshoot the border by rounding)."""
    cx, cy, bw, bh = (float(v) for v in obj["box"])
    x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x2, y2 = min(1.0, cx + bw / 2), min(1.0, cy + bh / 2)
    if x2 > x1 and y2 > y1:  # shrink by 1e-9 so float rounding cannot push an edge out again
        obj["box"] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1 - 1e-9, y2 - y1 - 1e-9]
    obj["points"] = [[min(PT_MAX, max(PT_MIN, float(p[0]))), min(PT_MAX, max(PT_MIN, float(p[1]))), int(p[2])]
                     if int(p[2]) else [0, 0, 0] for p in obj["points"]]
    return obj


def serialize_labels(objects):
    lines = []
    for obj in objects:
        cls = int(obj["class_id"])
        if cls not in range(N_CLASSES):
            raise ValueError(f"class_id must be 0..{N_CLASSES - 1}")
        box = [float(v) for v in obj["box"]]
        points = obj["points"]
        if len(box) != 4 or len(points) != 17:
            raise ValueError("Each object requires a box and 17 keypoint slots")
        cx, cy, bw, bh = box
        if not all(0 <= v <= 1 for v in box) or bw <= 0 or bh <= 0 or cx-bw/2 < 0 or cy-bh/2 < 0 or cx+bw/2 > 1 or cy+bh/2 > 1:
            raise ValueError("Bounding box must be normalized and inside the image")
        fields = [str(cls), *(f"{v:.7f}" for v in box)]
        for i, point in enumerate(points):
            if len(point) != 3:
                raise ValueError("Keypoints require x, y, visibility")
            x, y, vis = float(point[0]), float(point[1]), int(point[2])
            if vis not in (0, 1, 2) or (vis == 0 and (x != 0 or y != 0)) or \
                    (vis > 0 and not (PT_MIN <= x <= PT_MAX and PT_MIN <= y <= PT_MAX)):
                raise ValueError("Invalid normalized keypoint")
            if i >= CLASS_POINTS[cls] and vis:
                raise ValueError("This class does not use that keypoint slot")
            fields.extend([f"{x:.7f}", f"{y:.7f}", str(vis)])
        if cls in CAR_LIKE:
            pts = points
            if bool(int(pts[12][2])) != bool(int(pts[13][2])):
                raise ValueError("Vehicle front/rear midpoint slots must be paired")
            for slot, a, b in ((12, 2, 3), (13, 0, 1)):
                if int(pts[slot][2]) and (not int(pts[a][2]) or not int(pts[b][2]) or
                    any(abs(float(pts[slot][k])-(float(pts[a][k])+float(pts[b][k]))/2) > 2e-5 for k in (0, 1))):
                    raise ValueError("Vehicle heading midpoint must match its base corners")
        lines.append(" ".join(fields))
    return "".join(line + "\n" for line in lines)


PIPELINE_STAGES = [  # (key, label, what runs) -- must match road_data_pipeline/run_pipeline.py
    ("audit", "稽核與 CAN 配對", "mac_dataset_audit.py"),
    ("links", "整理影像資料包", "完整的 camera 資料包"),
    ("build", "自動標註", "車輛／車道線／路標 teacher、PersonStage 行人（yolo11m-pose）、yolo11x 卡車／機車"),
    ("heading", "車頭方向點", "add_vehicle_heading.py"),
    ("check", "標籤檢查", "check_vehicle_person_pose.py"),
    ("tracks", "追蹤 ID", "add_track_ids.py"),
    ("keyframes", "關鍵幀", "select_keyframes.py（依 CAN 距離／轉向）"),
    ("world", "3D 地面位置", "add_world_positions.py"),
]
STAGE_KEYS = [k for k, _, _ in PIPELINE_STAGES]
PIPELINE_SCRIPTS = ("run_pipeline.py", "run_mac_dataset_pipeline", "build_vehicle_person_pose.py",
                    "add_vehicle_heading.py", "check_vehicle_person_pose.py", "add_track_ids.py",
                    "add_world_positions.py", "mac_dataset_audit.py", "add_vehicle_types.py",
                    "select_keyframes.py")


def pid_alive(pid):
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}"], capture_output=True, text=True)
            return str(int(pid)) in out.stdout
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def source_packages(source: Path):
    """Camera packages under <source>/compress with their recorder manifest status."""
    out = []
    folder = Path(source) / "compress"
    if not folder.is_dir():
        return out
    for pkg in sorted(folder.iterdir()):
        if not pkg.is_dir() or pkg.name.startswith("."):
            continue
        status, frames = "invalid", 0
        try:
            manifest = read_json(pkg / "manifest.json")
            status = manifest.get("status", "")
            frames = manifest.get("files", {}).get("frames.jsonl", {}).get("rows", 0)
        except (OSError, ValueError):
            pass
        if pkg.name.endswith(".inprogress"):
            status = "inprogress"
        usable = status == "complete" and (pkg / "frames.jsonl").is_file()
        out.append({"package": pkg.name, "status": status, "frames": frames, "usable": usable})
    return out


def pipeline_progress(output: Path):
    """Per-stage completion read only from the files each step leaves behind."""
    pose = Path(output) / "pose_dataset"
    plan = {}
    if (pose / "split_plan.json").is_file():
        try:
            plan = read_json(pose / "split_plan.json")
        except (OSError, ValueError):
            plan = {}
    def stems(folder, pattern="*.json"):
        return {f.stem for f in Path(folder).glob(pattern) if not f.name.startswith(("._", "."))} \
            if Path(folder).is_dir() else set()
    built = set()
    for name in stems(pose / "packages"):
        split = plan.get(name, "")
        if (pose / "labels" / split / f"{name}.txt").is_file() or (pose / "labels" / split / name).is_dir():
            built.add(name)
    tracks, keyframes = set(), set()
    for split in ("train", "val"):
        tracks |= stems(pose / "tracks" / split)
        keyframes |= stems(pose / "keyframes" / split)
    done = {"build": built, "heading": stems(pose / "heading_reports"),
            "tracks": tracks, "keyframes": keyframes, "world": stems(pose / "world_reports")}
    validation = pose / "validation.json"
    audit = Path(output) / "recording_audit.json"
    stages = {}
    total = len(plan)
    for key in STAGE_KEYS:
        if key in done:
            stages[key] = {"done": len(done[key] & set(plan) if plan else done[key]), "total": total}
        elif key == "check":
            stages[key] = {"done": int(validation.is_file()), "total": 1,
                           "time": datetime.fromtimestamp(validation.stat().st_mtime).isoformat(timespec="minutes")
                           if validation.is_file() else None}
        elif key == "audit":
            stages[key] = {"done": int(audit.is_file()), "total": 1}
        else:
            stages[key] = {"done": total, "total": total} if total else {"done": 0, "total": 0}
    per_package = {name: [k for k in done if name in done[k]] for name in plan}
    return {"stages": stages, "packages": per_package, "total": total}


def pipeline_busy(output: Path):
    """Who is writing this output: a run_pipeline.py lock or any pipeline script mentioning it."""
    pose = Path(output) / "pose_dataset"
    lock = pose / ".pipeline_lock.json"
    if lock.is_file():
        try:
            info = read_json(lock)
            other_host = info.get("host") and info.get("host") != socket.gethostname()
            if other_host or pid_alive(info.get("pid")):  # runner treats other-host locks as live too
                return {"pid": info.get("pid"), "source": "lock", "detail": info}
        except (OSError, ValueError):
            pass
    if os.name != "nt":
        try:
            ps = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True, text=True, timeout=5)
            needle, hits = str(Path(output)), []
            for line in ps.stdout.splitlines():
                pid, _, cmd = line.strip().partition(" ")
                if needle in cmd and any(name in cmd for name in PIPELINE_SCRIPTS) and int(pid) != os.getpid():
                    hits.append((len(cmd), int(pid), cmd))  # shortest = the script itself, not a shell wrapper
            if hits:
                _, pid, cmd = min(hits)
                return {"pid": pid, "source": "process", "detail": {"command": cmd[:300]}}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


class AutoLabelJobs:
    """Queue of auto-label runs executed one at a time on this machine through
    road_data_pipeline/run_pipeline.py (owned by the pipeline). Progress comes from
    '@@progress {json}' lines on its stdout; everything else is kept as the log."""
    RUNNER = "run_pipeline.py"

    def __init__(self, viewer):
        self.viewer = viewer
        self.path = viewer.edits / "_autolabel_jobs.json"
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.proc = None
        self.jobs = []
        if self.path.is_file():
            try:
                self.jobs = read_json(self.path).get("jobs", [])
            except (OSError, ValueError):
                self.jobs = []
        for job in self.jobs:
            if job["state"] in ("running", "waiting"):
                job["state"], job["message"] = "interrupted", "檢視器重新啟動時中斷"
        self.logs = {}
        threading.Thread(target=self._loop, daemon=True).start()

    def python(self):
        found = self.viewer.relabel.pythons()
        return found[0] if found else sys.executable

    def _save(self):
        atomic_write(self.path, json.dumps({"jobs": self.jobs[-200:]}, ensure_ascii=False, indent=1))

    def status(self):
        with self.lock:
            jobs = [dict(j, log=list(self.logs.get(j["id"], []))[-60:]) for j in self.jobs[-50:]]
        return {"jobs": jobs[::-1], "runner": (PIPELINE_DIR / self.RUNNER).is_file(),
                "python": self.python(), "stages": [{"key": k, "label": l, "detail": d} for k, l, d in PIPELINE_STAGES]}

    def add(self, body):
        source = Path(str(body.get("source", ""))).expanduser()
        output = Path(str(body.get("output", ""))).expanduser()
        if not (source / "compress").is_dir():
            raise ValueError("原始資料夾需要包含 compress/（相機資料包）")
        if not str(body.get("output", "")).strip():
            raise ValueError("請指定輸出資料夾")
        if output.resolve() == source.resolve():
            raise ValueError("輸出資料夾不能和原始資料夾相同")
        stages = [s for s in STAGE_KEYS if s in set(body.get("stages") or STAGE_KEYS)]
        if not stages:
            raise ValueError("請至少選一個步驟")
        usable = {p["package"] for p in source_packages(source) if p["usable"]}
        packages = [p for p in (body.get("packages") or []) if p in usable]
        if body.get("packages") and not packages:
            raise ValueError("選取的資料包都不是完整的資料包")
        device = body.get("device", "auto")
        if device not in ("auto", "mps", "cuda", "cpu"):
            raise ValueError("device 必須是 auto/mps/cuda/cpu")
        workers = max(1, min(8, int(body.get("workers", 3))))
        with self.lock:
            for other in self.jobs:
                if other["state"] in ("queued", "waiting", "running") and \
                        other["output"] == str(output.resolve()) and other["stages"] == stages and \
                        sorted(other["packages"]) == sorted(packages):
                    raise ValueError(f"相同的任務已在佇列中（{other['name']}）")
        job = {"id": datetime.now().strftime("%Y%m%d_%H%M%S_") + f"{len(self.jobs) % 1000:03d}",
               "name": str(body.get("name", "")).strip()[:60] or source.name,
               "source": str(source.resolve()), "output": str(output.resolve()),
               "packages": packages, "package_count": len(packages) or len(usable),
               "stages": stages, "device": device, "workers": workers,
               "state": "queued", "created": now_iso(), "started": None, "finished": None,
               "progress": {}, "message": ""}
        with self.lock:
            self.jobs.append(job)
            self._save()
        self.wake.set()
        return job

    def cancel(self, job_id):
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
            if not job:
                raise KeyError("Unknown job")
            if job["state"] in ("queued", "waiting"):
                job["state"], job["finished"], job["message"] = "cancelled", now_iso(), "已取消"
            elif job["state"] == "running" and self.proc:
                job["cancel"] = True
                self.proc.terminate()
            self._save()
        self.wake.set()
        return job

    def _next(self):
        with self.lock:
            return next((j for j in self.jobs if j["state"] in ("queued", "waiting")), None)

    def _loop(self):
        while True:
            job = self._next()
            if not job:
                self.wake.wait(30)
                self.wake.clear()
                continue
            busy = pipeline_busy(Path(job["output"]))
            if busy:
                with self.lock:
                    if job["state"] == "cancelled":
                        continue
                    job["state"] = "waiting"
                    job["message"] = f"輸出資料夾正被其他流程使用（pid {busy['pid']}），完成後自動開始"
                    self._save()
                self.wake.wait(20)
                self.wake.clear()
                continue
            self._run(job)
            if job["state"] == "waiting":  # runner exited 3 (locked): don't spin
                self.wake.wait(20)
                self.wake.clear()

    def _run(self, job):
        runner = PIPELINE_DIR / self.RUNNER
        log = self.logs.setdefault(job["id"], [])
        with self.lock:
            if job["state"] == "cancelled":
                return
            job.update(state="running", started=now_iso(), message="")
            self._save()
        if not runner.is_file():
            with self.lock:
                job.update(state="error", finished=now_iso(),
                           message=f"找不到 {runner.name}（自動標註流程的執行器尚未安裝）")
                self._save()
            return
        cmd = [self.python(), "-u", str(runner), "--source", job["source"], "--output", job["output"],
               "--stages", ",".join(job["stages"]), "--device", job["device"], "--workers", str(job["workers"]),
               "--cpu-workers", str(job["workers"])]
        if job["packages"]:
            cmd += ["--packages", *job["packages"]]
        log_dir = Path(job["output"]) / "pipeline_logs"
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = (log_dir / f"{job['id']}.log").open("a", encoding="utf-8")
        except OSError:
            log_file = None
        code = None
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(PIPELINE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", bufsize=1,
                                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
            for line in self.proc.stdout:
                line = line.rstrip("\n")
                if log_file:
                    log_file.write(line + "\n")
                    log_file.flush()
                if line.startswith("@@progress "):
                    try:
                        event = json.loads(line[len("@@progress "):])
                    except ValueError:
                        continue
                    stage = event.get("stage")
                    if stage:
                        with self.lock:
                            entry = job["progress"].setdefault(stage, {})
                            running = entry.setdefault("running", {})
                            if "frame" in event:  # inside one package (several run in parallel)
                                running[event["package"]] = [event["frame"], event["frames"]]
                                continue
                            if event.get("package"):
                                running.pop(event["package"], None)
                            if event.get("state") in ("done", "error", "skip"):
                                running.clear()
                            entry.update({k: v for k, v in event.items() if k != "stage"})
                            if event.get("state") == "start":
                                job["message"] = dict((k, l) for k, l, _ in PIPELINE_STAGES).get(stage, stage)
                            self._save()
                    continue
                log.append(line)
                del log[:-400]
            code = self.proc.wait()
        except OSError as exc:
            log.append(f"無法啟動：{exc}")
        finally:
            self.proc = None
            if log_file:
                log_file.close()
        with self.lock:
            if job.pop("cancel", False):
                job.update(state="cancelled", message="已取消（執行中途停止）")
            elif code == 0:
                job.update(state="done", message="完成")
            elif code == 143 or code == -15:
                job.update(state="cancelled", message="已停止（收到終止訊號）")
            elif code == 3:
                job.update(state="waiting", message="輸出資料夾被鎖定，稍後重試")
            else:
                tail = next((l for l in reversed(log) if l.strip()), "")
                job.update(state="error", message=f"結束碼 {code}：{tail[:200]}")
            if job["state"] != "waiting":
                job["finished"] = now_iso()
            self._save()
        self.viewer._packages = None


def list_dirs(path: str):
    """Folder picker for the local-only UI: sub-folders of path (or the usual roots)."""
    if not path:
        roots = [Path.home()]
        if sys.platform == "darwin" and Path("/Volumes").is_dir():
            roots += [p for p in Path("/Volumes").iterdir() if p.is_dir()]
        if os.name == "nt":
            roots += [Path(f"{d}:\\") for d in "CDEFGHIJKLMNOPQRSTUVWXYZ" if Path(f"{d}:\\").exists()]
        entries = roots
        parent = None
    else:
        base = Path(path).expanduser()
        if not base.is_dir():
            raise ValueError("資料夾不存在")
        entries = sorted((p for p in base.iterdir()
                          if p.is_dir() and not p.name.startswith((".", "$"))), key=lambda p: p.name.lower())
        parent = str(base.parent) if base.parent != base else ""
    out = []
    for p in entries[:500]:
        try:
            out.append({"path": str(p), "name": p.name or str(p),
                        "source": (p / "compress").is_dir(), "output": (p / "pose_dataset").is_dir()})
        except OSError:
            continue
    return {"path": str(Path(path).expanduser()) if path else "", "parent": parent, "dirs": out}


class DatasetExport:
    """Background export of a training set to <root>/exports/<name>/ (one job at a time).

    Images are copied (exFAT cannot hard-link); an existing file with the same size is
    kept, so re-running the same export resumes. Labels prefer web_edits, are filtered
    to the chosen classes and optionally renumbered 0..n-1. Frames are subsampled every
    `stride` frames in each package's time order, or (stride "key") limited to the
    select_keyframes.py keyframes; the package split is kept.
    """
    NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")

    def __init__(self, viewer):
        self.viewer = viewer
        self.lock = threading.Lock()
        self.state = {"state": "idle"}

    def status(self):
        return dict(self.state)

    def settings(self, body):
        name = str(body.get("name", "")).strip()
        if not self.NAME.match(name):
            raise ValueError("Export name: letters, digits, _ . - only")
        all_names = [p["name"] for p in self.viewer.packages(refresh=True)]
        wanted = body.get("packages") or all_names
        unknown = set(wanted) - set(all_names)
        if unknown:
            raise KeyError(f"Unknown package: {sorted(unknown)[0]}")
        classes = sorted({int(c) for c in body.get("classes") or range(N_CLASSES)})
        if not classes or any(c not in range(N_CLASSES) for c in classes):
            raise ValueError("classes must be a non-empty subset of 0..5")
        keyframes = body.get("stride") == "key"
        stride = 1 if keyframes else int(body.get("stride", 1))
        if not 1 <= stride <= 1000:
            raise ValueError("stride must be 1..1000 or 'key'")
        spec = str(body.get("spec", "12")).lower()
        if spec not in ("12", "17", "legacy"):
            raise ValueError("spec must be 12 or legacy")
        if spec == "12" and body.get("remap", False):
            raise ValueError("12-slot object export uses fixed training class IDs; do not remap")
        return {"name": name, "packages": [n for n in all_names if n in set(wanted)], "classes": classes,
                "remap": bool(body.get("remap", False)), "only_with_classes": bool(body.get("only_with_classes", False)),
                "stride": stride, "keyframes": keyframes, "spec": spec}

    def start(self, body):
        cfg = self.settings(body)
        out = self.viewer.root / "exports" / cfg["name"]
        manifest = out / "manifest.json"
        if out.exists():
            previous = read_json(manifest).get("settings") if manifest.is_file() else None
            if previous != cfg:
                raise ValueError(f"exports/{cfg['name']} already exists with other settings; choose another name")
        with self.lock:
            if self.state.get("state") == "running":
                raise RuntimeError("Another export is running")
            self.state = {"state": "running", "phase": "scanning", "done": 0, "total": 0, "out": str(out), "settings": cfg}
        threading.Thread(target=self._run, args=(cfg, out), daemon=True).start()
        return self.status()

    def _run(self, cfg, out):
        try:
            v = self.viewer
            is_pose12 = cfg["spec"] == "12"
            names = list(TRAINING_CLASS_NAMES) if is_pose12 else ([CLASS_NAMES[c] for c in cfg["classes"]]
                                                                  if cfg["remap"] else list(CLASS_NAMES))
            index = {c: (i if cfg["remap"] else c) for i, c in enumerate(cfg["classes"])}
            plan, counts = [], {"frames": {"train": 0, "val": 0}, "instances": {n: 0 for n in names},
                               "skipped_without_classes": 0, "edited_frames": 0}
            for info in v.packages():
                if info["name"] not in cfg["packages"]:
                    continue
                keys = v.keyframes(info) if cfg.get("keyframes") else None
                if keys is not None and not keys:
                    counts.setdefault("packages_without_keyframes", []).append(info["name"])
                    continue
                for i, image in enumerate(v.images(info)):
                    if i % cfg["stride"] or (keys is not None and image.name not in keys):
                        continue
                    lines, edited = v.current_rows(info["name"], image.name)
                    rows = []
                    for line in lines:
                        fields = line.split()
                        if len(fields) != 56 or not fields[0].isdigit() or int(fields[0]) not in index:
                            continue
                        if is_pose12:
                            exported = export_training_row(line, "12")
                            if exported is not None:
                                rows.append(exported)
                        else:
                            rows.append(" ".join([str(index[int(fields[0])]), *output_row(line).split()[1:]]))
                    if cfg["only_with_classes"] and not rows:
                        counts["skipped_without_classes"] += 1
                        continue
                    plan.append((info["split"], info["name"], image, rows))
                    counts["frames"][info["split"]] += 1
                    counts["edited_frames"] += edited
                    for row in rows:
                        counts["instances"][names[int(row.split(" ", 1)[0])]] += 1
            self.state.update(phase="copying", total=len(plan))
            for done, (split, name, image, rows) in enumerate(plan, 1):
                target = out / "images" / split / name / image.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not (target.is_file() and target.stat().st_size == image.stat().st_size):
                    shutil.copyfile(image, target)
                label = out / "labels" / split / name / (image.stem + ".txt")
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("".join(r + "\n" for r in rows), encoding="ascii")
                if done % 50 == 0 or done == len(plan):
                    self.state["done"] = done
            for split in ("train", "val"):  # ultralytics requires both folders to exist
                for kind in ("images", "labels"):
                    (out / kind / split).mkdir(parents=True, exist_ok=True)
            counts["warnings"] = [f"{split} split is empty" for split in ("train", "val")
                                  if not counts["frames"][split]]
            (out / "data.yaml").write_text(data_yaml(out.as_posix(), names, cfg["spec"]), encoding="utf-8")
            atomic_write(out / "manifest.json", json.dumps(
                {"settings": cfg, "names": names, "counts": counts, "source": str(v.root),
                 "labels": "web_edits preferred over pose_dataset/labels (packed per package)",
                 "created_at": now_iso()},
                ensure_ascii=False, indent=2))
            self.state.update(state="done", phase="done", done=len(plan), counts=counts)
        except Exception as exc:  # report to the UI instead of dying silently
            self.state.update(state="error", error=f"{type(exc).__name__}: {exc}")


class Viewer:
    def __init__(self, root: Path, relabel: RelabelWorker | None = None):
        self.root = root.expanduser().resolve()
        self.relabel = relabel or RelabelWorker(enabled=False)
        self.pose = self.root / "pose_dataset"
        self.edits = self.root / "web_edits"
        self.audit_path = self.root / "recording_audit.json"
        self.audit = read_json(self.audit_path) if self.audit_path.is_file() else {}
        self.by_camera = {p["camera_package"]: Path(p["can_context_jsonl"]).name
                          for p in self.audit.get("paired_batches", [])
                          if p.get("camera_package") and p.get("can_context_jsonl")}
        self.context_cache = {}
        self.track_cache = {}
        self.ledger_cache = {}
        self.overrides_cache = {}
        # bumped by this process's own overrides / ledger writes: part of the tracks() key, so
        # in-process writes never depend on mtime granularity (exFAT: 10 ms) or a size change
        self.write_gen = {}
        self.stem_cache = {}
        self.pitch_cache = {}
        self.packed_cache = {}
        self.report_cache = {}
        self.rows_cache = {}
        self.count_cache = {}
        self._pkg_locks = {}
        self._pkg_locks_guard = threading.Lock()
        self.keyframe_cache = {}
        self._packages = None
        self.exporter = DatasetExport(self)
        self.autolabel = AutoLabelJobs(self)

    def pkg_lock(self, name):
        """Per-package RLock: single-flight fill of packed_cache / track_cache / rows_cache /
        report_cache, so parallel cold requests for one package build once while different
        packages load in parallel. Re-entrant (track_rows -> tracks -> packed); no code path
        holds one package's lock while taking another's."""
        with self._pkg_locks_guard:
            lock = self._pkg_locks.get(name)
            if lock is None:
                lock = self._pkg_locks[name] = threading.RLock()
            return lock

    # ---------- packages ----------
    def packages(self, refresh=False):
        if self._packages is not None and not refresh:
            return self._packages
        plan_path = self.pose / "split_plan.json"
        plan = read_json(plan_path) if plan_path.is_file() else {}
        result = []
        for marker in sorted((self.pose / "packages").glob("*.json")):
            if marker.name.startswith("._"):
                continue
            try:
                report = read_json(marker)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            name = report.get("package", marker.stem)
            result.append({"name": name, "split": report.get("split", plan.get(name, "")),
                           "image_dir": report.get("image_dir"),
                           "images": report.get("counts", {}).get("images", 0),
                           "instances": sum(v for k, v in report.get("counts", {}).items()
                                            if k in set(CLASS_NAMES)),
                           "skipped": len(report.get("skipped", [])),
                           "can_context": self.by_camera.get(name)})
        self._packages = result
        return result

    def package_paths(self, name: str):
        for info in self.packages():
            if info["name"] == name:
                return info
        raise KeyError("Unknown package")

    def image_dir(self, info):
        """Packed layout: the build marker's image_dir (raw frames, relative to pose_dataset).
        Legacy layout: pose_dataset/images/<split>/<package>."""
        raw = info.get("image_dir")
        if raw:
            path = Path(raw)
            return path if path.is_absolute() else (self.pose / path).resolve()
        return self.pose / "images" / info["split"] / info["name"]

    def packed(self, info):
        """{image: [rows]} of a packed label file, cached by mtime; None for the legacy layout."""
        path = self.pose / "labels" / info["split"] / f"{info['name']}.txt"
        if not path.is_file():
            return None
        mtime = path.stat().st_mtime_ns
        cached = self.packed_cache.get(info["name"])
        if cached and cached[0] == mtime:
            return cached[1]
        with self.pkg_lock(info["name"]):  # parallel cold requests share one dict (id() keys stem_index)
            cached = self.packed_cache.get(info["name"])
            if cached and cached[0] == mtime:
                return cached[1]
            frames = read_packed(path)
            self.packed_cache[info["name"]] = (mtime, frames)
            return frames

    def packed_stamp(self, info):
        """Stable cache key of the packed label file: (mtime_ns, size), None for the legacy layout."""
        path = self.pose / "labels" / info["split"] / f"{info['name']}.txt"
        try:
            st = path.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    def original_rows(self, name, filename):
        """Teacher rows of one frame (read-only); None when the frame has no original label."""
        info = self.package_paths(name)
        frames = self.packed(info)
        if frames is not None:
            return frames.get(filename)
        path = self.pose / "labels" / info["split"] / name / f"{Path(filename).stem}.txt"
        return path.read_text(encoding="ascii").splitlines() if path.is_file() else None

    def current_rows(self, name, filename):
        """(rows, edited): web_edits override when present, else the original rows."""
        _, edited = self.label_paths(name, filename)
        if edited.is_file():
            return edited.read_text(encoding="ascii").splitlines(), True
        return self.original_rows(name, filename) or [], False

    def current_objects(self, name, filename):
        rows, edited = self.current_rows(name, filename)
        return parse_rows(rows), edited

    def edit_dir(self, info):
        return self.edits / info["split"] / info["name"]

    def label_paths(self, name: str, filename: str):
        """(legacy original path, web_edits path). Use original_rows() to read originals."""
        info = self.package_paths(name)
        stem = Path(filename).stem
        original = self.pose / "labels" / info["split"] / name / f"{stem}.txt"
        edited = self.edit_dir(info) / f"{stem}.txt"
        return original, edited

    def images(self, info):
        folder = self.image_dir(info)
        frames = self.packed(info)
        if frames is not None:  # only frames the build accepted, in label (time) order
            return [folder / name for name in sorted(frames)]
        return [p for p in sorted(folder.glob("*.jpg")) if not p.name.startswith("._")]

    def frame_counts(self, info):
        """[(objects, per-class counts, edited)] per image in images() order, for /api/frames.
        Cached per frame by its web_edits mtime (one scandir), so reopening a package or
        reloading the frame list no longer re-reads and re-parses every edited frame."""
        name = info["name"]
        base = self.packed_stamp(info)  # None = legacy per-frame originals: no reuse
        stamps = dict(self.edits_signature(info))
        cached = self.count_cache.get(name)
        rows = cached[1] if cached and base is not None and cached[0] == base else {}
        out = []
        for image in self.images(info):
            stamp = stamps.get(image.stem + ".txt")
            hit = rows.get(image.stem)
            if hit is None or hit[0] != stamp:
                objs, edited = self.current_objects(name, image.name)
                counts = [0] * N_CLASSES
                for obj in objs:
                    if 0 <= obj["class_id"] < N_CLASSES:
                        counts[obj["class_id"]] += 1
                hit = rows[image.stem] = (stamp, (len(objs), tuple(counts), edited))
            out.append(hit[1])
        self.count_cache[name] = (base, rows)
        return out

    def edited_count(self, info):
        folder = self.edit_dir(info)
        return sum(1 for p in folder.glob("*.txt") if not p.name.startswith(".")) if folder.is_dir() else 0

    # ---------- keyframes (select_keyframes.py sidecar: frames labelled by hand for YOLO) ----------
    def keyframes(self, info):
        """{image name: reason} or {} when the package has no keyframe sidecar."""
        path = self.pose / "keyframes" / info["split"] / f"{info['name']}.json"
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return {}
        hit = self.keyframe_cache.get(info["name"])
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            keys = read_json(path).get("keyframes", {})
        except (OSError, ValueError):
            keys = {}
        self.keyframe_cache[info["name"]] = (stamp, keys)
        return keys

    # ---------- CAN ----------
    def can_context(self, name: str):
        if name in self.context_cache:
            return self.context_cache[name]
        info = self.package_paths(name)
        can_name = info.get("can_context")
        context = {}
        if can_name:
            path = self.root / "can_context" / can_name
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            if row.get("file"):
                                context[row["file"]] = row
        self.context_cache[name] = context
        return context

    # ---------- track IDs (sidecar from add_track_ids.py; labels never change) ----------
    def tracks(self, name):
        """add_track_ids.py sidecar with the viewer's overrides applied (track splits and IDs
        given to boxes added by hand, web_edits/_track_overrides/<package>.json)."""
        info = self.package_paths(name)
        path = self.pose / "tracks" / info["split"] / f"{name}.json"
        if not path.is_file():
            return None
        opath, lpath = self.overrides_path(name), self.ledger_path(name)
        gen = self.write_gen.get
        key = (file_stamp(path), (file_stamp(opath), gen(("ov", name), 0)),  # sidecar, overrides, ID ledger
               (file_stamp(lpath), gen(("ledger", name), 0)))
        cached = self.track_cache.get(name)
        if cached and cached[0] == key:
            return cached[1]
        with self.pkg_lock(name):  # single-flight: _apply_overrides walks the whole package
            cached = self.track_cache.get(name)
            if cached and cached[0] == key:
                return cached[1]
            data = read_json(path)
            ov = self.track_overrides(name)
            ledger = self.ledger(name)
            if ov["splits"] or ov["extra"] or ledger:
                data = self._apply_overrides(name, data, ov, ledger)
            self.track_cache[name] = (key, data)
            return data

    # ---------- track overrides (viewer-side; the sidecar itself is never rewritten) ----------
    def overrides_path(self, name):
        return self.edits / "_track_overrides" / f"{name}.json"

    def track_overrides(self, name):
        """Fresh (mutable) copy of the package's overrides; the parsed file is cached by
        (mtime, size) and dropped on this process's own writes (write_overrides)."""
        path = self.overrides_path(name)
        stamp = file_stamp(path)
        cached = self.overrides_cache.get(name)
        if cached and cached[0] == stamp:
            ov = json.loads(cached[1])
        else:
            try:
                raw = path.read_text(encoding="utf-8") if stamp is not None else "{}"
                ov = json.loads(raw)
            except (OSError, json.JSONDecodeError):
                raw, ov = "{}", {}
            self.overrides_cache[name] = (stamp, raw)
        return {"splits": ov.get("splits", []), "extra": ov.get("extra", {}), "next_tid": ov.get("next_tid"),
                "next_lane_tid": ov.get("next_lane_tid")}

    def bump_write(self, kind, name):
        """Mark an in-process write of the overrides ("ov") or ledger ("ledger") of a package."""
        with self._pkg_locks_guard:  # leaf lock (callers may hold STATE_LOCK)
            self.write_gen[(kind, name)] = self.write_gen.get((kind, name), 0) + 1

    def write_overrides(self, name, ov):
        path = self.overrides_path(name)
        try:
            if not ov["splits"] and not ov["extra"]:
                if path.is_file():
                    path.unlink()
                return
            atomic_write(path, json.dumps(ov, ensure_ascii=False, indent=1))
        finally:
            self.overrides_cache.pop(name, None)
            self.bump_write("ov", name)

    def stem_index(self, name):
        info = self.package_paths(name)
        key = id(self.packed(info))
        cached = self.stem_cache.get(name)
        if cached and cached[0] == key:
            return cached[1]
        index = {p.stem: i for i, p in enumerate(self.images(info))}
        self.stem_cache[name] = (key, index)
        return index

    # ---------- ID ledger: track IDs saved with the edits (web_edits/_track_ids/<package>.json) ----------
    # Track IDs used to be re-derived on every read by matching edited boxes back to the original
    # rows (IoU >= .5), so a redrawn / re-auto-labelled box lost its ID, and a rebuild (row count
    # change) dropped every ID of the frame. The ledger stores, per edited frame, the ID of every
    # row as last saved plus its box, so IDs follow edits incrementally:
    #   {"frames": {stem: {"sig", "ids", "cls", "boxes", "locked", "ns"}}}
    # sig: class+box signature of the rows the ids belong to; locked: 1 = confirmed by a person
    # (saved in the viewer / accepted re-track suggestion); ns: number of track splits that
    # existed when written (later splits are applied on read).
    def ledger_path(self, name):
        return self.edits / "_track_ids" / f"{name}.json"

    def ledger(self, name):
        """Cached by (mtime, size); write_ledger drops the cache on this process's own writes."""
        path = self.ledger_path(name)
        stamp = file_stamp(path)
        if stamp is None:
            return {}
        cached = self.ledger_cache.get(name)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            frames = read_json(path).get("frames", {})
        except (OSError, json.JSONDecodeError):
            frames = {}
        self.ledger_cache[name] = (stamp, frames)
        return frames

    def write_ledger(self, name, updates):
        """updates: {stem: entry | None}. Returns the previous entries (for undo)."""
        with STATE_LOCK:
            frames = dict(self.ledger(name))
            before = {stem: frames.get(stem) for stem in updates}
            for stem, entry in updates.items():
                if entry is None:
                    frames.pop(stem, None)
                else:
                    frames[stem] = entry
            path = self.ledger_path(name)
            if frames:
                atomic_write(path, json.dumps({"version": 1, "frames": frames}, ensure_ascii=False,
                                              separators=(",", ":")))
            elif path.is_file():
                path.unlink()
            self.ledger_cache.pop(name, None)
            self.bump_write("ledger", name)
        return before

    @staticmethod
    def rows_sig(objects):
        return hashlib.sha1(";".join(f"{o['class_id']} " + " ".join(f"{v:.5f}" for v in o["box"])
                                     for o in objects).encode()).hexdigest()[:16]

    def ledger_entry(self, name, objects, ids, locked):
        nsplits = len(self.track_overrides(name)["splits"])
        return {"sig": self.rows_sig(objects), "ids": [None if t is None else int(t) for t in ids],
                "cls": [o["class_id"] for o in objects], "boxes": [[round(v, 5) for v in o["box"]] for o in objects],
                "locked": [1 if (lk and t is not None) else 0 for t, lk in zip(ids, locked)], "ns": nsplits}

    def _ledger_ids(self, name, entry):
        """Entry ids with the splits made after it was written applied."""
        splits = self.track_overrides(name)["splits"][entry.get("ns", 0):]
        if not splits:
            return list(entry["ids"])
        k = self.stem_index(name).get(entry.get("_stem"), -1)
        out = []
        for tid in entry["ids"]:
            for sp in splits:
                if tid == sp["tid"] and k >= sp["from"]:
                    tid = sp["new"]
            out.append(tid)
        return out

    def ledger_locked(self, name, stem):
        """Track IDs a person confirmed in this frame."""
        entry = self.ledger(name).get(stem)
        if not entry:
            return set()
        ids = self._ledger_ids(name, {**entry, "_stem": stem})
        return {t for t, lk in zip(ids, entry.get("locked", [])) if lk and t is not None}

    def _ledger_match(self, name, stem, objects):
        """IDs from the ledger for the current objects: exact when the rows are unchanged, else
        by box overlap with the rows as last saved (same track group, lanes excluded)."""
        entry = self.ledger(name).get(stem)
        if not entry:
            return None
        ids = self._ledger_ids(name, {**entry, "_stem": stem})
        if entry.get("sig") == self.rows_sig(objects) and len(ids) == len(objects):
            return ids
        out = [None] * len(objects)
        pairs = []
        for i, obj in enumerate(objects):
            g = TRACK_GROUP.get(obj["class_id"])
            if not g or obj["class_id"] == LANE_CLASS:
                continue
            for j, (tid, cls, box) in enumerate(zip(ids, entry["cls"], entry["boxes"])):
                if tid is not None and TRACK_GROUP.get(cls) == g:
                    score = self._box_iou(obj["box"], box)
                    if score >= LEDGER_MIN_IOU:
                        pairs.append((score, i, j))
        used = set()
        for _, i, j in sorted(pairs, reverse=True):
            if out[i] is None and j not in used and ids[j] not in out:
                out[i] = ids[j]
                used.add(j)
        return out

    def ledger_after_edit(self, name, filename, objects, ids, locked_ids=()):
        """Entry for a frame rewritten by a track operation: ids per new object; a row keeps its
        lock when its ID was confirmed before (or is listed in locked_ids)."""
        keep = self.ledger_locked(name, Path(filename).stem) | set(locked_ids)
        return self.ledger_entry(name, objects, ids, [t in keep for t in ids])

    def _apply_overrides(self, name, data, ov, ledger=None):
        """Splits: from frame index `from` on, track `tid` is called `new`. Extra: boxes added
        in the viewer that belong to a track (matched by box in frame_track_ids). Track stats
        (first/last/n/classes) are recomputed from the original rows plus the extras."""
        index = self.stem_index(name)
        frames = {}
        for stem, ids in data["frames"].items():
            k = index.get(stem, -1)
            out = []
            for tid in ids:
                for sp in ov["splits"]:
                    if tid == sp["tid"] and k >= sp["from"]:
                        tid = sp["new"]
                out.append(tid)
            frames[stem] = out
        info = self.package_paths(name)
        stats = {}

        def count(tid, k, cls):
            t = stats.setdefault(str(tid), {"classes": {}, "first": k, "last": k, "n": 0})
            t["classes"][str(cls)] = t["classes"].get(str(cls), 0) + 1
            t["first"], t["last"], t["n"] = min(t["first"], k), max(t["last"], k), t["n"] + 1

        ledger = ledger or {}
        ledger_frames = {}
        for img in self.images(info):
            k = index[img.stem]
            entry = ledger.get(img.stem)
            if entry:
                lids = self._ledger_ids(name, {**entry, "_stem": img.stem}) if ov["splits"][entry.get("ns", 0):] else entry["ids"]
                ledger_frames[img.stem] = lids
                for tid, cls in zip(lids, entry["cls"]):
                    if tid is not None:
                        count(tid, k, cls)
                continue
            ids = frames.get(img.stem) or []
            rows = self.original_rows(name, img.name) or []
            if len(rows) == len(ids):
                for tid, row in zip(ids, rows):
                    if tid is not None:
                        count(tid, k, int(row.split(" ", 1)[0]))
            for ex in ov["extra"].get(img.stem, []):
                if ex["cls"] != LANE_CLASS or ex["tid"] not in ids:
                    count(ex["tid"], k, ex["cls"])
        for t in stats.values():
            t["cls"] = int(max(t["classes"], key=t["classes"].get))
        return {**data, "frames": frames, "tracks": stats, "extra": ov["extra"], "ledger": ledger_frames}

    def new_track_id(self, name, ov, lane=False):
        data = self.tracks(name) or {"tracks": {}}
        tids = [int(t) for t in data["tracks"]] + [sp["new"] for sp in ov["splits"]]
        key = "next_lane_tid" if lane else "next_tid"
        eligible = [t for t in tids if t >= LANE_SPLIT_ID_START] if lane else [t for t in tids if t < LANE_ID_START]
        floor = LANE_SPLIT_ID_START - 1 if lane else 0
        ov[key] = max([*eligible, ov.get(key) or floor]) + 1
        return ov[key]

    def frame_pitch(self, name, filename):
        """Per-frame camera pitch correction written by add_world_positions.py (deg, source)."""
        info = self.package_paths(name)
        path = self.pose / "world" / info["split"] / f"{name}.jsonl"
        if not path.is_file():
            return 0.0, "static"
        mtime = path.stat().st_mtime_ns
        cached = self.pitch_cache.get(name)
        if not cached or cached[0] != mtime:
            table = {}
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("file"):
                            table[Path(row["file"]).name] = (float(row.get("pitch_offset_deg") or 0.0),
                                                             row.get("pitch_source", "static"))
            cached = self.pitch_cache[name] = (mtime, table)
        return cached[1].get(filename, (0.0, "static"))

    def camera(self):
        """Fitted ground-plane camera (camera_model.py --dump), or None."""
        path = CALIBRATION.with_name(CALIBRATION.stem + ".fitted.json")
        try:
            spec = read_json(path)
            return {k: spec[k] for k in CAMERA_FIELDS if k in spec}
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _box_iou(a, b):
        ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
        bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
        ix, iy = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
        if ix <= 0 or iy <= 0:
            return 0.0
        inter = ix * iy
        return inter / (a[2] * a[3] + b[2] * b[3] - inter)

    def frame_track_ids(self, name, filename, objects, edited, use_extra=True, use_ledger=True):
        """Track ID per object of the current label (None = unknown). The ID ledger (IDs saved
        with the edits) wins; objects it does not cover are matched back to the original rows
        by lane curve or box overlap (same track group)."""
        data = self.tracks(name)
        if not data:
            return None
        if use_ledger:
            known = self._ledger_match(name, Path(filename).stem, objects)
            if known is not None:
                if all(t is not None for t in known):
                    return known
                derived = self.frame_track_ids(name, filename, objects, edited, use_extra, use_ledger=False) \
                    or [None] * len(objects)
                taken = {t for t in known if t is not None}
                for i, t in enumerate(derived):
                    if known[i] is None and t is not None and t not in taken:
                        known[i] = t
                        taken.add(t)
                return known
        stem = Path(filename).stem
        ids = data["frames"].get(stem)
        out = [None] * len(objects)
        if use_extra and edited:
            lanes = {ex["lane"]: ex["tid"] for ex in (data.get("extra") or {}).get(stem, [])
                     if ex.get("lane") and str(ex["tid"]) in data["tracks"]}
            if lanes:
                for i, obj in enumerate(objects):
                    if obj["class_id"] == LANE_CLASS:
                        out[i] = lanes.pop(lane_key(obj), None)
        if ids is None:
            if use_extra:
                self._match_extra(data, filename, objects, out)
            return out
        base = parse_rows(self.original_rows(name, filename) or []) if edited else objects
        if len(base) != len(ids):  # labels changed after tracking: stale
            return [None] * len(objects)
        if not edited:
            out = list(ids)
            if use_extra:
                self._match_extra(data, filename, objects, out)
            return out
        pairs = []
        taken = {t for t in out if t is not None}
        lanes = {j: lane_profile(row["points"]) for j, row in enumerate(base) if row["class_id"] == LANE_CLASS}
        for i, obj in enumerate(objects):
            if out[i] is not None:
                continue
            g = TRACK_GROUP.get(obj["class_id"])
            profile = lane_profile(obj["points"]) if obj["class_id"] == LANE_CLASS else None
            for j, row in enumerate(base):
                if not g or g != TRACK_GROUP.get(row["class_id"]) or ids[j] is None or ids[j] in taken:
                    continue
                if obj["class_id"] == LANE_CLASS:
                    distance = lane_distance(lanes[j], profile)
                    if distance is not None:
                        pairs.append((2 - distance, i, j))
                else:
                    score = self._box_iou(obj["box"], row["box"])
                    if score >= .5:
                        pairs.append((score, i, j))
        used = set()
        for _, i, j in sorted(pairs, reverse=True):
            if out[i] is None and j not in used:
                out[i] = ids[j]
                used.add(j)
        if use_extra:
            self._match_extra(data, filename, objects, out)
        return out

    def _match_extra(self, data, filename, objects, out):
        """Boxes added by hand that were given a track ID (accepted gap fill, see save_frame)."""
        extra = (data.get("extra") or {}).get(Path(filename).stem) or []
        taken = {t for t in out if t is not None}
        for ex in extra:
            if ex["tid"] in taken or ex["cls"] == LANE_CLASS:
                continue
            best, score = None, .5
            for i, obj in enumerate(objects):
                if out[i] is None and TRACK_GROUP.get(obj["class_id"]) == TRACK_GROUP.get(ex["cls"]):
                    v = self._box_iou(obj["box"], ex["box"])
                    if v >= score:
                        best, score = i, v
            if best is not None:
                out[best] = ex["tid"]
                taken.add(ex["tid"])

    def track_summary(self, name, tids):
        data = self.tracks(name)
        if not data:
            return {}
        return {str(t): data["tracks"].get(str(t)) for t in set(tids) if t is not None}

    TRACK_OPS = ("delete", "class", "flip", "majority", "reverse", "rigid", "transfer", "split",
                 "lane_reverse", "lane_adjust")

    def original_lane(self, name, filename, tid, data):
        ids = data["frames"].get(Path(filename).stem) or []
        rows = parse_rows(self.original_rows(name, filename) or [])
        return next((row for row, t in zip(rows, ids) if t == tid and row["class_id"] == LANE_CLASS), None)

    def track_op(self, body):
        """Apply one operation to whole tracks over many frames.
        op: delete | class (cls) | flip (left-right) | majority (each track -> its majority class)
            | reverse (front<->rear) | rigid (rigid corner completion, needs the worker)
            | transfer (carry `source`, the car as labelled in `file`, to the other frames with
              the camera model; needs the worker) | split (from `file` on the track gets a new ID)
            | lane_reverse (reverse lane slot order) | lane_adjust (carry a saved lateral edit).
        tid (one track) or tids (several, one undo). scope: all | forward | backward | range
        (`range`: [first, last] package frame indices, inclusive); `only` = explicit frames.
        dry_run lists the frames; a real run writes web_edits and pushes one entry on the
        package's persistent undo stack (web_edits/_track_undo/<package>.json)."""
        name = body.get("package", "")
        info = self.package_paths(name)
        data = self.tracks(name)
        if not data:
            raise ValueError("This package has no track IDs (run add_track_ids.py)")
        op = body.get("op")
        if op not in self.TRACK_OPS:
            raise ValueError("op must be one of " + ", ".join(self.TRACK_OPS))
        tids = [int(t) for t in (body.get("tids") or [body.get("tid")]) if t is not None]
        if not tids:
            raise ValueError("No track given")
        target = {}
        for tid in tids:
            if op == "class":
                cls = int(body.get("cls", -1))
                if cls not in TRACK_GROUP or cls == LANE_CLASS:
                    raise ValueError("Track class change supports car, person, sign, truck and motorcycle")
            elif op == "majority":
                cls = next((t["cls"] for t in self.track_report(name).get("flicker", []) if t["tid"] == tid),
                           (data["tracks"].get(str(tid)) or {}).get("cls"))
            else:
                cls = None
            target[tid] = cls
        all_stems = [p.stem for p in self.images(info)]
        pivot = Path(body.get("file", "")).stem
        k0 = all_stems.index(pivot) if pivot in all_stems else 0
        if op == "split":
            return self._track_split(name, data, tids[0], k0, all_stems, body)
        scope = body.get("scope", "all")
        if scope == "all":
            lo, hi = 0, len(all_stems) - 1
        elif scope == "forward":
            lo, hi = k0, len(all_stems) - 1
        elif scope == "backward":
            lo, hi = 0, k0
        elif scope == "range":
            lo, hi = sorted(int(v) for v in body.get("range", [])[:2]) if len(body.get("range", [])) >= 2 else (None, None)
            if lo is None or lo < 0 or hi >= len(all_stems):
                raise ValueError("range must be [first, last] frame indices inside the package")
        else:
            raise ValueError("scope must be all, forward, backward or range")
        stems = all_stems[lo:hi + 1]
        if body.get("only"):  # explicit frame list (e.g. one reversed-heading run)
            only = {Path(f).stem for f in body["only"]}
            stems = [st for st in stems if st in only]
        if op == "transfer":
            stems = [st for st in stems if st != pivot]  # the source frame is the reference
            source = body.get("source") or {}
            if len(source.get("points", [])) != 17 or len(source.get("box", [])) != 4:
                raise ValueError("transfer needs the source car (points and box)")
        if op == "lane_adjust":
            if len(tids) != 1 or pivot not in all_stems:
                raise ValueError("Select one lane and a source frame")
            source_file = pivot + ".jpg"
            before = self.original_lane(name, source_file, tids[0], data)
            source, edited = self.current_objects(name, source_file)
            source_ids = self.frame_track_ids(name, source_file, source, edited) or []
            after = next((o for o, t in zip(source, source_ids) if t == tids[0] and o["class_id"] == LANE_CLASS), None)
            if not before or not after or lane_key(before) == lane_key(after):
                raise ValueError("先修正此幀的車道線並儲存")
            profiles = [lane_profile(o["points"]) for o in (before, after)]
            if any(p is None for p in profiles):
                raise ValueError("車道線有效點位或高度範圍不足")
            stems = [st for st in stems if st != pivot]
        extra = data.get("extra") or {}
        frames, objs_by_file, hits_by_file, ids_by_file = [], {}, {}, {}
        for stem in stems:
            if not set(target) & set(data["frames"].get(stem) or ()) and \
                    not set(target) & set((data.get("ledger") or {}).get(stem) or ()) and \
                    not any(ex["tid"] in target for ex in extra.get(stem, [])):
                continue
            filename = stem + ".jpg"
            objects, edited = self.current_objects(name, filename)
            ids = self.frame_track_ids(name, filename, objects, edited) or []
            hit = [i for i, t in enumerate(ids) if t in target]
            if op in ("class", "majority"):
                hit = [i for i in hit if target[ids[i]] is not None and objects[i]["class_id"] != target[ids[i]]]
            if op == "flip":
                hit = [i for i in hit if any(p[2] for p in objects[i]["points"])]
            if op in ("reverse", "transfer"):
                hit = [i for i in hit if objects[i]["class_id"] in CAR_LIKE]
            if op == "lane_reverse":
                hit = [i for i in hit if objects[i]["class_id"] == LANE_CLASS and
                       sum(1 for p in objects[i]["points"][:15] if p[2]) >= 2]
            if op == "lane_adjust":
                hit = [i for i in hit if self.apply_lane_adjustment(name, filename, data, objects, ids, i, profiles)]
            if op == "rigid":
                hit = [i for i in hit if objects[i]["class_id"] in CAR_LIKE and
                       not all(p[2] for p in objects[i]["points"][:12]) and
                       sum(1 for p in objects[i]["points"][:12] if p[2]) >= 3]
            if not hit:
                continue
            frames.append(filename)
            objs_by_file[filename], hits_by_file[filename], ids_by_file[filename] = objects, hit, ids
        result = {"tid": tids[0], "tids": tids, "op": op, "frames": frames, "count": len(frames),
                  "track": data["tracks"].get(str(tids[0]))}
        if body.get("dry_run") or not frames:
            return {**result, "undo": None}
        skipped = []
        if op in ("rigid", "transfer"):
            skipped = self._geometry_track_op(name, op, body, objs_by_file, hits_by_file)
        writes, post_ids = {}, {}
        for filename in frames:
            if filename in skipped:
                continue
            objects, hit = objs_by_file[filename], hits_by_file[filename]
            if op == "delete":
                objects = [o for i, o in enumerate(objects) if i not in hit]
            elif op == "flip":
                for i in hit:
                    flip_object(objects[i])
            elif op == "reverse":
                for i in hit:
                    reverse_object(objects[i])
            elif op == "lane_reverse":
                for i in hit:
                    pts = objects[i]["points"]
                    present = [k for k in range(15) if pts[k][2]]
                    reversed_points = [pts[k] for k in reversed(present)]
                    for k, p in zip(present, reversed_points):
                        pts[k] = p
            elif op in ("class", "majority"):
                ids = ids_by_file[filename]
                for i in hit:
                    o, cls = objects[i], target[ids[i]]
                    keep = o["class_id"] in CAR_LIKE and cls in CAR_LIKE
                    o["class_id"] = cls
                    if not keep:
                        o["points"] = [[0, 0, 0] for _ in range(17)]
            writes[filename] = serialize_labels([clip_box(o) for o in objects])
            ids = ids_by_file[filename]
            post_ids[filename] = [t for i, t in enumerate(ids) if i not in hit] if op == "delete" else list(ids)
        # every frame is validated above before anything is written
        undo = {}
        for filename, content in writes.items():
            _, edit_path = self.label_paths(name, filename)
            undo[filename] = edit_path.read_text(encoding="ascii") if edit_path.is_file() else None
            atomic_write(edit_path, content, encoding="ascii")
        if not writes:
            return {**result, "frames": [], "count": 0, "skipped": skipped, "undo": None,
                    "undo_stack": self.track_undo_stack(name)}
        ledger_before = self.write_ledger(name, {
            Path(f).stem: self.ledger_after_edit(name, f, parse_rows(c.splitlines()), post_ids[f])
            for f, c in writes.items()})
        entry = self.push_track_undo(name, str(body.get("label") or f"{op} T{tids[0]}"), undo, ledger=ledger_before)
        if writes and self.jobs().get(name, {}).get("status", "new") == "new":
            self.update_job(name, {"status": "in_progress"})
        return {**result, "frames": list(writes), "count": len(writes), "skipped": skipped,
                "undo": entry, "undo_stack": self.track_undo_stack(name)}

    def apply_lane_adjustment(self, name, filename, data, objects, ids, i, profiles):
        original = self.original_lane(name, filename, ids[i], data)
        obj = objects[i]
        if obj["class_id"] != LANE_CLASS or not original or lane_key(original) != lane_key(obj):
            return False  # Preserve previously edited target curves.
        adjusted = adjust_lane(obj, *profiles)
        if adjusted is None:
            return False
        objects[i] = adjusted
        if self.frame_track_ids(name, filename, objects, True) == ids:
            return True
        objects[i] = obj
        return False

    def _geometry_track_op(self, name, op, body, objs_by_file, hits_by_file):
        """rigid / transfer through the worker, one batched request. Edits objects in place;
        returns the frames left unchanged (no corner could be filled / poor transfer fit)."""
        info = self.package_paths(name)
        files = list(objs_by_file)
        size = jpeg_size(self.image_dir(info) / files[0])
        if not size:
            raise KeyError("Image not found")
        items, where = [], []
        for filename in files:
            pitch = self.frame_pitch(name, filename)[0]
            for i in hits_by_file[filename]:
                o = objs_by_file[filename][i]
                items.append({"points": o["points"], "box": o["box"], "cls": o["class_id"], "pitch_deg": pitch})
                where.append((filename, i))
        if op == "rigid":
            reply = self.relabel.request({"op": "complete_car", "size": list(size), "items": items})
        else:
            src = body["source"]
            src_pitch = self.frame_pitch(name, Path(body.get("file", "")).name)[0]
            reply = self.relabel.request({"op": "transfer_car", "size": list(size), "targets": items,
                                          "source": {"points": src["points"], "box": src["box"],
                                                     "pitch_deg": src_pitch}})
        changed = set()
        for (filename, i), item in zip(where, reply["items"]):
            o = objs_by_file[filename][i]
            if op == "rigid" and not item.get("filled"):
                continue
            if op == "transfer" and item.get("box_err", 1) > TRANSFER_MAX_BOX_ERR:
                continue
            pts = [[float(v) for v in p] for p in item["points"]]
            o["points"] = [[p[0], p[1], int(p[2])] if int(p[2]) else [0, 0, 0] for p in pts]
            car_mid(o)
            changed.add(filename)
        return [f for f in files if f not in changed]

    def _track_split(self, name, data, tid, k0, all_stems, body):
        """From frame k0 on, `tid` becomes a new track (fixes an ID switch before deleting)."""
        t = data["tracks"].get(str(tid))
        if not t:
            raise ValueError(f"Unknown track T{tid}")
        after = [all_stems[k] + ".jpg" for k in range(max(k0, t["first"]), t["last"] + 1)
                 if tid in (data["frames"].get(all_stems[k]) or ()) or
                 tid in ((data.get("ledger") or {}).get(all_stems[k]) or ()) or
                 any(ex["tid"] == tid for ex in (data.get("extra") or {}).get(all_stems[k], []))]
        if k0 <= t["first"] or not after:
            raise ValueError("Split point must be inside the track (after its first frame)")
        result = {"tid": tid, "tids": [tid], "op": "split", "frames": after, "count": len(after), "track": t}
        if body.get("dry_run"):
            return {**result, "undo": None}
        with STATE_LOCK:
            ov = self.track_overrides(name)
            new = self.new_track_id(name, ov, lane=t["cls"] == LANE_CLASS)
            ov["splits"].append({"tid": tid, "from": k0, "new": new, "at": now_iso()})
            for stem, extras in ov["extra"].items():  # hand-added boxes follow the split too
                if self.stem_index(name).get(stem, -1) >= k0:
                    for ex in extras:
                        if ex["tid"] == tid:
                            ex["tid"] = new
            self.write_overrides(name, ov)
        entry = self.push_track_undo(name, str(body.get("label") or f"split T{tid} -> T{new}"), {},
                                     split={"tid": tid, "new": new})
        return {**result, "new_tid": new, "undo": entry, "undo_stack": self.track_undo_stack(name)}

    # ---------- re-track: run the tracker on the current labels, suggest ID fixes ----------
    def _tracker(self):
        if str(PIPELINE_DIR) not in sys.path:
            sys.path.append(str(PIPELINE_DIR))
        import add_track_ids  # standard library only (shares lane_geometry with the viewer)
        return add_track_ids

    def retrack(self, name):
        """Re-run add_track_ids' association on the labels as they are now (web_edits applied)
        and compare its chains with the current IDs. Lanes are left alone. Returns suggestions,
        each a list of (frame, object) -> track ID changes; nothing is written here.
          fill   objects without an ID that the tracker puts on an existing track (or a new one)
          merge  one chain carries two IDs that never appear in the same frame -> one ID
          split  one ID sits on two chains that overlap in time (two objects) -> new ID
        Objects whose ID a person confirmed (ledger lock) are counted in `locked`."""
        tracker = self._tracker()
        if not self.tracks(name):
            raise ValueError("This package has no track IDs (run add_track_ids.py)")
        info = self.package_paths(name)
        can = {Path(f).stem: row for f, row in self.can_context(name).items()}
        labels, current = {}, []
        for k, img in enumerate(self.images(info)):
            objects, edited = self.current_objects(name, img.name)
            ids = self.frame_track_ids(name, img.name, objects, edited) or [None] * len(objects)
            locked = self.ledger_locked(name, img.stem)
            labels[img.stem] = [f"{o['class_id']} {o['box'][0]} {o['box'][1]} {o['box'][2]} {o['box'][3]}"
                                if o["class_id"] != LANE_CLASS else "" for o in objects]
            current.append((img.stem, objects, ids, [t in locked for t in ids]))
        chains, _ = tracker.track_package(labels, can)
        members = {}   # chain -> [(k, i, tid, locked)]
        frames_of = {}  # tid -> {k}
        for k, (stem, objects, ids, locks) in enumerate(current):
            for i, (obj, tid, lk) in enumerate(zip(objects, ids, locks)):
                if obj["class_id"] == LANE_CLASS:
                    continue
                if tid is not None:
                    frames_of.setdefault(tid, set()).add(k)
                c = chains[stem][i]
                if c is not None:
                    members.setdefault(c, []).append((k, i, tid, lk))
        suggestions = []

        def add(kind, items, to, frm=None):
            if not items:
                return
            ks = sorted(k for k, _, _, _ in items)
            cls = Counter(current[k][1][i]["class_id"] for k, i, _, _ in items).most_common(1)[0][0]
            suggestions.append({"type": kind, "from": frm, "to": to, "cls": cls, "count": len(items),
                                "first": ks[0], "last": ks[-1], "locked": sum(1 for *_, lk in items if lk),
                                "changes": [[current[k][0], i] for k, i, _, _ in items]})

        owner = {}  # tid -> chain where it is dominant (for split detection)
        for c, items in sorted(members.items()):
            votes = Counter(t for _, _, t, _ in items if t is not None)
            locked_votes = Counter(t for _, _, t, lk in items if t is not None and lk)
            main = max(votes, key=lambda t: (locked_votes[t], votes[t], -t)) if votes else None
            if main is not None:
                if main in owner:
                    prev = owner[main]
                    overlap = {k for k, _, t, _ in members[prev] if t == main} & {k for k, _, t, _ in items if t == main}
                    if overlap:  # same ID on two simultaneous chains: the smaller one is another object
                        small = c if len(items) <= len(members[prev]) else prev
                        moved = [m for m in members[small] if m[2] == main]
                        add("split", moved, "new", main)
                        if small == prev:
                            owner[main] = c
                        continue
                owner.setdefault(main, c)
            for other in votes:
                if other == main or votes[other] < RETRACK_MIN_RUN:
                    continue
                if main is not None and frames_of.get(other, set()) & frames_of.get(main, set()):
                    continue  # both IDs appear in one frame: really two objects
                add("merge", [m for m in items if m[2] == other], main, other)
            if len(items) >= RETRACK_MIN_RUN or main is not None:
                add("fill", [m for m in items if m[2] is None], main if main is not None else "new")
        for n, s in enumerate(suggestions):
            s["id"] = n
        suggestions.sort(key=lambda s: (s["locked"] > 0, -s["count"]))
        sig = hashlib.sha1(json.dumps([[s["type"], s["from"], s["to"], s["changes"]] for s in suggestions]).encode()).hexdigest()[:16]
        counts = Counter(s["type"] for s in suggestions)
        return {"package": name, "signature": sig, "suggestions": suggestions,
                "summary": {k: counts.get(k, 0) for k in ("fill", "merge", "split")},
                "objects": sum(s["count"] for s in suggestions)}

    def retrack_apply(self, body):
        """Apply accepted re-track suggestions (`accept`: suggestion ids) to the ID ledger. The
        `signature` from the listing must still match (labels unchanged since). Labels are never
        touched; one entry on the track undo stack."""
        name = body.get("package", "")
        result = self.retrack(name)
        if body.get("signature") != result["signature"]:
            raise ValueError("標籤在列出建議後有變動，請重新執行「重新追蹤」")
        accept = {int(v) for v in body.get("accept") or []}
        chosen = [s for s in result["suggestions"] if s["id"] in accept]
        if not chosen:
            raise ValueError("沒有選取任何建議")
        with STATE_LOCK:
            ov = self.track_overrides(name)
            news = {}
            for s in chosen:  # new_track_id advances ov["next_tid"], so each call gets a fresh ID
                if s["to"] == "new":
                    news[s["id"]] = self.new_track_id(name, ov)
            if news:
                self.write_overrides(name, ov)
        changes = {}
        for s in chosen:
            to = news.get(s["id"], s["to"])
            for stem, i in s["changes"]:
                changes.setdefault(stem, {})[i] = to
        updates, accepted = {}, set()
        for stem, assign in changes.items():
            filename = stem + ".jpg"
            objects, edited = self.current_objects(name, filename)
            ids = self.frame_track_ids(name, filename, objects, edited) or [None] * len(objects)
            for i, to in assign.items():
                ids[i] = to
            accepted |= set(assign.values())
            updates[stem] = self.ledger_after_edit(name, filename, objects, ids, locked_ids=assign.values())
        before = self.write_ledger(name, updates)
        label = str(body.get("label") or f"重新追蹤：套用 {len(chosen)} 項建議")
        entry = self.push_track_undo(name, label, {}, ledger=before, count=len(updates))
        return {"applied": len(chosen), "frames": len(updates), "new_tids": sorted(news.values()),
                "undo": entry, "undo_stack": self.track_undo_stack(name)}

    # ---------- persistent undo for track operations ----------
    def track_undo_path(self, name):
        return self.edits / "_track_undo" / f"{name}.json"

    def _read_undo(self, name):
        path = self.track_undo_path(name)
        try:
            return read_json(path) if path.is_file() else []
        except (OSError, json.JSONDecodeError):
            return []

    def push_track_undo(self, name, label, frames, split=None, extras=None, ledger=None, count=None):
        """split: {"tid", "new"} of a track split, undone by removing just that split.
        extras: {stem: previous override extra list or None}, restored on undo.
        ledger: {stem: previous ID-ledger entry or None}, restored on undo."""
        entry = {"label": label[:120], "count": len(frames) if count is None else count,
                 "created_at": now_iso(), "frames": frames}
        if ledger:
            entry["ledger"] = ledger
        if split:
            entry["split"] = split
        if extras:
            entry["extras"] = extras
        with STATE_LOCK:
            stack = self._read_undo(name)[-(TRACK_UNDO_DEPTH - 1):] + [entry]
            atomic_write(self.track_undo_path(name), json.dumps(stack, ensure_ascii=False))
        return {"label": entry["label"], "count": entry["count"], "created_at": entry["created_at"]}

    def track_undo_stack(self, name):
        self.package_paths(name)
        return [{"label": e["label"], "count": e["count"], "created_at": e["created_at"],
                 "split": "split" in e} for e in self._read_undo(name)]

    def track_undo(self, body):
        """Pop and restore the newest track operation of a package (frames and overrides).
        A legacy body with an explicit `undo` {file: content|null} map is still accepted."""
        name = body.get("package", "")
        self.package_paths(name)
        if body.get("undo"):
            frames, split, extras = body["undo"], None, None
        else:
            with STATE_LOCK:
                stack = self._read_undo(name)
                if not stack:
                    raise ValueError("Nothing to undo")
                entry = stack.pop()
                atomic_write(self.track_undo_path(name), json.dumps(stack, ensure_ascii=False))
            frames, split = entry["frames"], entry.get("split")
            extras = entry.get("extras")
            if entry.get("ledger"):
                self.write_ledger(name, entry["ledger"])
        restored = 0
        for filename, content in (frames or {}).items():
            if not valid_jpg(filename):
                raise ValueError("Invalid filename")
            _, edit_path = self.label_paths(name, filename)
            if content is None:
                if edit_path.is_file():
                    edit_path.unlink()
            else:
                serialize_labels([o for o in map(parse_line, content.splitlines()) if o])  # validate
                atomic_write(edit_path, content, encoding="ascii")
            restored += 1
        if split:
            with STATE_LOCK:
                ov = self.track_overrides(name)
                ov["splits"] = [sp for sp in ov["splits"] if sp["new"] != split["new"]]
                for listed in ov["extra"].values():
                    for ex in listed:
                        if ex["tid"] == split["new"]:
                            ex["tid"] = split["tid"]
                self.write_overrides(name, ov)
            renamed = {stem: {**e, "ids": [split["tid"] if t == split["new"] else t for t in e["ids"]]}
                       for stem, e in self.ledger(name).items() if split["new"] in e["ids"]}
            if renamed:
                self.write_ledger(name, renamed)
        if extras:
            with STATE_LOCK:
                ov = self.track_overrides(name)
                for stem, previous in extras.items():
                    if previous:
                        ov["extra"][stem] = previous
                    else:
                        ov["extra"].pop(stem, None)
                self.write_overrides(name, ov)
        return {"restored": restored, "undo_stack": self.track_undo_stack(name)}

    def frame_extras(self, name, filename, parsed, tids):
        """Override entries giving objects of a saved frame the track IDs in `tids` where matching
        against the original rows would not (hand-added boxes, lanes that were redrawn)."""
        matched = self.frame_track_ids(name, filename, parsed, True, use_extra=False, use_ledger=False) or [None] * len(parsed)
        want = []
        for o, t, m in zip(parsed, tids, matched):
            if t is None:
                continue
            t = int(t)
            cls = o["class_id"]
            if cls == LANE_CLASS:
                if t != m and t not in [ex["tid"] for ex in want] and t >= LANE_ID_START:
                    want.append({"tid": t, "cls": cls, "box": o["box"], "lane": lane_key(o)})
            elif m is None and t not in matched and t < LANE_ID_START:
                want.append({"tid": t, "cls": cls, "box": [round(v, 6) for v in o["box"]]})
        return want

    def save_frame(self, data):
        """Write web_edits for one frame. `tids` (optional, one per object) gives hand-added
        boxes a track ID (e.g. an accepted gap fill) when box matching finds none."""
        name, filename = data.get("package", ""), data.get("file", "")
        if not valid_jpg(filename):
            raise ValueError("Invalid filename")
        info = self.package_paths(name)
        if not (self.image_dir(info) / filename).is_file():
            raise KeyError("Image not found")
        _, edited = self.label_paths(name, filename)
        objects = data.get("objects", [])
        content = serialize_labels(objects)
        tracked = bool(self.tracks(name))
        if tracked:  # the frame as it was, so replaced boxes can hand their IDs on
            prev_objects, prev_edited = self.current_objects(name, filename)
            prev_ids = self.frame_track_ids(name, filename, prev_objects, prev_edited) or []
        atomic_write(edited, content, encoding="ascii")
        tids = data.get("tids")
        given = isinstance(tids, list) and len(tids) == len(objects)
        track_ids = None
        if tracked:
            parsed = parse_rows(content.splitlines())
            track_ids = self._inherit_ids(name, filename, parsed, tids if given else None, prev_objects, prev_ids)
            # saved by a person looking at the frame (tids sent) -> confirmed; propagate etc. -> not
            self.write_ledger(name, {Path(filename).stem: self.ledger_entry(name, parsed, track_ids, [given] * len(parsed))})
        if given and tracked:
            stem = Path(filename).stem
            want = self.frame_extras(name, filename, parse_rows(content.splitlines()), tids)
            with STATE_LOCK:
                ov = self.track_overrides(name)
                if want != ov["extra"].get(stem, []):
                    if want:
                        ov["extra"][stem] = want
                    else:
                        ov["extra"].pop(stem, None)
                    self.write_overrides(name, ov)
        if self.jobs().get(name, {}).get("status", "new") == "new":
            self.update_job(name, {"status": "in_progress"})
        return {"saved": True, "is_override": True, "objects": len(objects), "track_ids": track_ids}

    def _inherit_ids(self, name, filename, parsed, tids, prev_objects, prev_ids):
        """Track IDs for a frame being saved: the IDs sent by the page; then, for objects
        without one, the ledger / original-row match; then the ID of a box from the previous
        version of this frame that is gone now and overlaps it (re-auto-labelled or redrawn
        objects keep their track). Each ID is used once."""
        out = [None if t is None else int(t) for t in (tids or [None] * len(parsed))]
        taken = {t for t in out if t is not None}
        if None in out:
            derived = self.frame_track_ids(name, filename, parsed, True) or []
            for i, t in enumerate(derived):
                if out[i] is None and t is not None and t not in taken:
                    out[i] = t
                    taken.add(t)
        if None in out:
            pairs = []
            for i, obj in enumerate(parsed):
                g = TRACK_GROUP.get(obj["class_id"])
                if out[i] is not None or not g or obj["class_id"] == LANE_CLASS:
                    continue
                for j, (old, t) in enumerate(zip(prev_objects, prev_ids)):
                    if t is not None and t not in taken and TRACK_GROUP.get(old["class_id"]) == g:
                        score = self._box_iou(obj["box"], old["box"])
                        if score >= LEDGER_MIN_IOU:
                            pairs.append((score, i, t))
            for _, i, t in sorted(pairs, reverse=True):
                if out[i] is None and t not in taken:
                    out[i] = t
                    taken.add(t)
        return out

    def track_rows(self, name, stamps=None):
        """[(stem, [current objects], [track id per object])] in time order. web_edits are
        applied (ids matched back by box), so fixes made in the viewer drop out of the report.
        Cached per frame: after one save only that frame is re-read and re-matched (a full
        rebuild of an edited 1800-frame package takes ~0.5-0.9 s and ran on every frame step).
        A frame row is reused while the track sidecar, the overrides, the set of known track IDs
        and the packed labels are unchanged, and that frame's web_edits (mtime, size) and its
        ID-ledger entry are unchanged. The ledger is keyed per frame (not by file stamp) because
        every save rewrites it. Callers must not mutate the rows."""
        info = self.package_paths(name)
        data = self.tracks(name)  # refresh track_cache
        tkey = self.track_cache.get(name, ((None, None, None),))[0]
        base = (tkey[0], tkey[1], self.packed_stamp(info), tuple(sorted((data or {}).get("tracks", {}))))
        stamps = dict(self.edits_signature(info) if stamps is None else stamps)
        ledger = self.ledger(name)
        with self.pkg_lock(name):
            cached = self.rows_cache.get(name)
            rows = cached[1] if cached and cached[0] == base else {}
            out = []
            for img in self.images(info):
                stamp = (stamps.get(img.stem + ".txt"), ledger.get(img.stem))
                hit = rows.get(img.stem)
                if hit is None or hit[0] != stamp:
                    objects, edited = self.current_objects(name, img.name)
                    ids = self.frame_track_ids(name, img.name, objects, edited) or [None] * len(objects)
                    hit = rows[img.stem] = (stamp, (img.stem, objects, ids))
                out.append(hit[1])
            self.rows_cache[name] = (base, rows)
        return out

    def edits_signature(self, info):
        folder = self.edit_dir(info)
        if not folder.is_dir():
            return ()
        # (name, (mtime, size)): size too, since exFAT mtimes are coarse (10 ms) and the per-frame
        # caches (track_rows, frame_counts) trust this stamp.
        return tuple(sorted((e.name, (st.st_mtime_ns, st.st_size)) for e in os.scandir(folder)
                            if e.name.endswith(".txt") for st in (e.stat(),)))

    def track_report(self, name):
        """Per-package checks built on track IDs: class flicker (car<->truck), heading
        reversals inside a track, and short gaps (missed detections) worth filling."""
        return self._report_rows(name)[0]

    def _report_rows(self, name):
        """(report, track_rows) for the current labels; cached until tracks, overrides, packed
        labels or any web_edits file of the package change."""
        data = self.tracks(name)
        if not data:
            return {"available": False}, []
        info = self.package_paths(name)
        stamps = self.edits_signature(info)
        key = (self.track_cache[name][0], self.packed_stamp(info), stamps)
        cached = self.report_cache.get(name)
        if cached and cached[0] == key:
            return cached[1], cached[2]
        rows = self.track_rows(name, stamps)
        with self.pkg_lock(name):  # a parallel request may have built it meanwhile
            cached = self.report_cache.get(name)
            if cached and cached[0] == key:
                return cached[1], cached[2]
            report = self._build_report(rows)
            self.report_cache[name] = (key, report, rows)
        return report, rows

    def _build_report(self, rows):
        seen, heads, classes = {}, {}, {}
        for idx, (stem, objects, ids) in enumerate(rows):
            for obj, tid in zip(objects, ids):
                if tid is None:
                    continue
                seen.setdefault(tid, []).append(idx)
                counts = classes.setdefault(tid, {})
                counts[str(obj["class_id"])] = counts.get(str(obj["class_id"]), 0) + 1
                v = heading_vec(obj)
                if v:
                    heads.setdefault(tid, []).append((idx, v))
        flicker = []
        for tid, counts in classes.items():
            if len(counts) > 1:
                n, top = sum(counts.values()), max(counts, key=counts.get)
                flicker.append({"tid": tid, "classes": counts, "cls": int(top), "n": n,
                                "first": seen[tid][0], "last": seen[tid][-1], "minority": n - counts[top]})
        flicker.sort(key=lambda x: -x["minority"])
        reversals = []
        for tid, samples in heads.items():
            flagged = []
            lo = 0  # samples are in frame order: slide a +-7 frame window instead of rescanning all
            for k, (idx, (vx, vy)) in enumerate(samples):
                while samples[lo][0] < idx - 7:
                    lo += 1
                near = []
                for j in range(lo, len(samples)):
                    i2, v = samples[j]
                    if i2 > idx + 7:
                        break
                    if j != k:
                        near.append(v)
                if len(near) < 3:
                    continue
                mx, my = sum(v[0] for v in near) / len(near), sum(v[1] for v in near) / len(near)
                m = (mx * mx + my * my) ** .5
                if m > .5 and (vx * mx + vy * my) / m < -.3:
                    flagged.append(idx)
            run = []
            for idx in flagged + [None]:
                if run and (idx is None or idx - run[-1] > 2):
                    reversals.append({"tid": tid, "first": run[0], "last": run[-1], "frames": run,
                                      "files": [rows[i][0] + ".jpg" for i in run]})
                    run = []
                if idx is not None:
                    run.append(idx)
        reversals.sort(key=lambda r: r["first"])
        gaps = []
        for tid, idxs in seen.items():
            if str(LANE_CLASS) in classes[tid]:
                continue  # Lane slots can shift with changing visibility; no box interpolation.
            if len(idxs) < GAP_MIN_TRACK:
                continue
            for a, b in zip(idxs, idxs[1:]):
                if not 2 <= b - a <= GAP_MAX + 1:
                    continue
                oa = next(o for o, t in zip(rows[a][1], rows[a][2]) if t == tid)
                ob = next(o for o, t in zip(rows[b][1], rows[b][2]) if t == tid)
                group = TRACK_GROUP.get(oa["class_id"])
                open_frames = []  # missing frames not yet filled by hand (box near the interpolation)
                for f in range(a + 1, b):
                    guess = lerp_object(oa, ob, (f - a) / (b - a))
                    if not any(TRACK_GROUP.get(o["class_id"]) == group and t is None
                               and self._box_iou(o["box"], guess["box"]) > .5
                               for o, t in zip(rows[f][1], rows[f][2])):
                        open_frames.append(f)
                if open_frames:
                    gaps.append({"tid": tid, "after": a, "before": b, "missing": len(open_frames),
                                 "frames": open_frames,
                                 "cls": int(max(classes[tid], key=classes[tid].get))})
        gaps.sort(key=lambda g: g["after"])
        return {"available": True, "flicker": flicker, "reversals": reversals, "gaps": gaps,
                "gap_frames": sum(g["missing"] for g in gaps)}

    def gap_candidates(self, name, filename):
        """Interpolated boxes for tracks missing in this frame between two nearby sightings."""
        report, rows = self._report_rows(name)
        if not report.get("available"):
            return []
        stems = [r[0] for r in rows]
        stem = Path(filename).stem
        if stem not in stems:
            return []
        f = stems.index(stem)
        current = rows[f][1]
        out = []
        for g in report["gaps"]:
            if f not in g["frames"]:
                continue
            def pick(i):
                return next((o for o, t in zip(rows[i][1], rows[i][2]) if t == g["tid"]), None)
            a, b = pick(g["after"]), pick(g["before"])
            if not a or not b:
                continue
            obj = lerp_object(a, b, (f - g["after"]) / (g["before"] - g["after"]))
            group = TRACK_GROUP.get(obj["class_id"])
            if any(TRACK_GROUP.get(o["class_id"]) == group and self._box_iou(o["box"], obj["box"]) > .5 for o in current):
                continue  # already filled
            obj.update(tid=g["tid"], source="gap", score=None)
            out.append(obj)
        return out

    # ---------- jobs / review ----------
    def jobs(self):
        path = self.edits / "_jobs.json"
        try:
            return read_json(path) if path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def update_job(self, name, changes):
        self.package_paths(name)
        with STATE_LOCK:
            jobs = self.jobs()
            job = jobs.get(name, {"status": "new", "assignee": "", "note": ""})
            if "status" in changes:
                if changes["status"] not in JOB_STATES:
                    raise ValueError("Unknown job status")
                job["status"] = changes["status"]
            for key in ("assignee", "note"):
                if key in changes:
                    job[key] = str(changes[key])[:200]
            job["updated_at"] = now_iso()
            jobs[name] = job
            atomic_write(self.edits / "_jobs.json", json.dumps(jobs, ensure_ascii=False, indent=2))
            return job

    def review_path(self, name):
        self.package_paths(name)
        return self.edits / "_review" / f"{name}.json"

    def review(self, name):
        path = self.review_path(name)
        try:
            data = read_json(path) if path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            data = {}
        data.setdefault("frames", {})
        data.setdefault("issues", [])
        return data

    def update_review(self, name, body):
        action = body.get("action")
        with STATE_LOCK:
            data = self.review(name)
            if action == "status":
                file, status = body.get("file", ""), body.get("status", "")
                if status not in FRAME_STATES or Path(file).name != file:
                    raise ValueError("Invalid frame status")
                if status:
                    data["frames"][file] = {"status": status, "updated_at": now_iso()}
                else:
                    data["frames"].pop(file, None)
            elif action == "add_issue":
                issue = body.get("issue", {})
                file = str(issue.get("file", ""))
                if Path(file).name != file or not file:
                    raise ValueError("Invalid issue frame")
                data["issues"].append({"id": f"{int(time.time()*1000)}-{len(data['issues'])}",
                                       "file": file, "x": float(issue.get("x", 0)), "y": float(issue.get("y", 0)),
                                       "text": str(issue.get("text", ""))[:1000], "resolved": False,
                                       "created_at": now_iso()})
            elif action in ("resolve_issue", "delete_issue"):
                issue_id = body.get("id")
                if action == "delete_issue":
                    data["issues"] = [i for i in data["issues"] if i["id"] != issue_id]
                else:
                    for issue in data["issues"]:
                        if issue["id"] == issue_id:
                            issue["resolved"] = bool(body.get("resolved", True))
            else:
                raise ValueError("Unknown review action")
            atomic_write(self.review_path(name), json.dumps(data, ensure_ascii=False, indent=2))
            return data

    def package_summary(self, info, jobs):
        review = self.review(info["name"])
        states = [v.get("status") for v in review["frames"].values()]
        job = jobs.get(info["name"], {})
        return {**info, "edited": self.edited_count(info), "keyframes": len(self.keyframes(info)),
                "done": states.count("done"), "fix": states.count("fix"),
                "open_issues": sum(1 for i in review["issues"] if not i.get("resolved")),
                "status": job.get("status", "new"), "assignee": job.get("assignee", ""),
                "note": job.get("note", ""), "updated_at": job.get("updated_at")}

    # ---------- relabel (candidates only; never writes) ----------
    def follow_car(self, body):
        name, filename = body.get("package", ""), body.get("file", "")
        if not valid_jpg(filename):
            raise ValueError("Invalid filename")
        tid = int(body["tid"])
        source = body["source"]
        serialize_labels([source])
        slots = sorted(set(body["slots"]))
        if source["class_id"] != 0 or not slots or any(type(k) is not int or not 0 <= k < 12 for k in slots):
            raise ValueError("Expected corrected car corners")
        images = self.images(self.package_paths(name))
        start = next((i for i, image in enumerate(images) if image.name == filename), None)
        if start is None:
            raise KeyError("Image not found")
        targets = []
        previous_box = source["box"]
        for image in images[start:start + 6]:
            objects, edited = self.current_objects(name, image.name)
            ids = self.frame_track_ids(name, image.name, objects, edited) or []
            hits = [i for i, t in enumerate(ids) if t == tid]
            if len(hits) != 1:
                break
            obj = objects[hits[0]]
            if obj["class_id"] != 0 or self._box_iou(previous_box, obj["box"]) < .4:
                break
            if any(i != hits[0] and other["class_id"] in CAR_LIKE and
                   self._box_iou(other["box"], obj["box"]) >= .35 for i, other in enumerate(objects)):
                break
            previous_box = obj["box"]
            if image.name != filename:
                targets.append({**obj, "image": str(image), "pitch_deg": self.frame_pitch(name, image.name)[0],
                                "edited": edited, "file": image.name})
        if not targets:
            return {"candidates": []}
        reply = self.relabel.request({
            "op": "follow_car", "slots": slots, "targets": targets,
            "source": {**source, "image": str(images[start]), "pitch_deg": self.frame_pitch(name, filename)[0]},
        })
        candidates = []
        for target, changes in zip(targets, reply["items"]):
            if changes and not target["edited"]:
                candidates.append({"file": target["file"], "tid": tid, "box": target["box"],
                                   "points": target["points"], "changes": changes})
        return {"candidates": candidates}

    LANE_TRACK_CHUNK = 60

    def lane_track(self, body):
        """Track one lane from a seed annotation, one chunk of frames per call (worker op track_lane).
        First call: file + object (the lane as drawn in that frame). Later calls: the returned state.
        direction 1 = later frames, -1 = earlier. tid 0 = a lane without a track ID."""
        name, tid = body.get("package", ""), int(body.get("tid") or 0)
        direction = -1 if int(body.get("direction", 1)) < 0 else 1
        count = min(self.LANE_TRACK_CHUNK, max(1, int(body.get("count", 25))))
        data = self.tracks(name)
        if tid and (not data or (data["tracks"].get(str(tid)) or {}).get("cls") != LANE_CLASS):
            raise ValueError("找不到這條車道線軌跡")
        images = self.images(self.package_paths(name))
        positions = {image.name: i for i, image in enumerate(images)}
        request = {"op": "track_lane"}
        state = body.get("state")
        if state:
            last = state.get("file")
            if last not in positions or not isinstance(state.get("worker"), dict):
                raise ValueError("追蹤狀態無效，請重新開始")
            request["state"] = {**state["worker"], "image": str(images[positions[last]])}
        else:
            last = body.get("file", "")
            if last not in positions:
                raise ValueError("找不到起始影格")
            row = parse_rows(serialize_labels([clip_box({**(body.get("object") or {})})]).splitlines())
            if not row or row[0]["class_id"] != LANE_CLASS or sum(bool(p[2]) for p in row[0]["points"][:15]) < 2:
                raise ValueError("請先選取一條至少有 2 個點的車道線")
            base = self.original_lane(name, last, tid, data) if tid else None
            request["seed"] = {"image": str(images[positions[last]]), "points": row[0]["points"],
                               "base": base["points"] if base else []}
        k = positions[last]
        order = range(k + direction, k + direction * (count + 1), direction)
        targets, before = [], {}
        for i in (i for i in order if 0 <= i < len(images)):
            filename = images[i].name
            current, edited = self.current_objects(name, filename)
            ids = (self.frame_track_ids(name, filename, current, edited) if data else None) or [None] * len(current)
            lane = next((o for o, t in zip(current, ids) if tid and t == tid and o["class_id"] == LANE_CLASS), None)
            original = self.original_lane(name, filename, tid, data) if tid else None
            targets.append({
                "file": filename, "image": str(images[i]), "base": lane["points"] if lane else None,
                "removed": bool(edited and lane is None and original is not None),
                "protected": bool(edited and lane is not None and (original is None or lane_key(lane) != lane_key(original))),
                "others": [{"points": o["points"], "tid": t} for o, t in zip(current, ids)
                           if o["class_id"] == LANE_CLASS and o is not lane]})
            before[filename] = lane
        if not targets:
            return {"items": [], "state": state, "reason": "end", "joined": None, "explored": 0}
        result = self.relabel.request({**request, "targets": targets})
        items = []
        for item in result["items"]:
            if item.get("object"):
                obj = parse_rows(serialize_labels([clip_box(item["object"])]).splitlines())[0]
                items.append({"file": item["file"], "mode": item["mode"], "object": obj, "before": before[item["file"]]})
            else:
                items.append({"file": item["file"], "mode": item["mode"]})
        worker = dict(result["state"])
        reached = Path(worker.pop("image")).name
        reason = result["reason"] or ("end" if len(targets) < count else None)
        return {"items": items, "state": {"file": reached, "worker": worker}, "reason": reason,
                "joined": result.get("joined"), "explored": result["explored"]}

    def lane_apply(self, body):
        """Write accepted lane-track results to many frames at once (one track undo entry).
        items: [{file, object, before}] where `before` is the lane it replaces (as it was when
        tracked) or null to add a lane. seed: {file, object} the tracked lane in the seed frame.
        A lane without a track ID (tid 0) gets a new lane track ID so track operations work on it."""
        name, tid = body.get("package", ""), int(body.get("tid") or 0)
        self.package_paths(name)
        data = self.tracks(name)
        entries = list(body.get("items") or [])
        if not entries:
            raise ValueError("沒有要套用的影格")
        seed = body.get("seed")
        if seed:
            entries.insert(0, {"file": seed.get("file"), "object": seed.get("object"), "before": seed.get("object")})
        with STATE_LOCK:
            ov = self.track_overrides(name)
            use = tid or (self.new_track_id(name, ov, lane=True) if data else None)
        normal = lambda obj: parse_rows(serialize_labels([clip_box({**obj})]).splitlines())[0]
        writes, frame_ids, skipped = {}, {}, []
        for entry in entries:
            filename = entry.get("file", "")
            if not valid_jpg(filename) or filename in writes:
                continue
            obj = normal(entry.get("object") or {})
            if obj["class_id"] != LANE_CLASS:
                raise ValueError("只能套用車道線")
            objects, edited = self.current_objects(name, filename)
            ids = (self.frame_track_ids(name, filename, objects, edited) if data else None) or [None] * len(objects)
            if entry.get("before"):
                key = lane_key(normal(entry["before"]))
                i = next((i for i, o in enumerate(objects) if o["class_id"] == LANE_CLASS and lane_key(o) == key), None)
                if i is None:
                    skipped.append(filename)  # changed since it was tracked
                    continue
                objects[i] = obj
                ids[i] = use
            else:
                if use is not None and use in ids:
                    skipped.append(filename)
                    continue
                objects.append(obj)
                ids.append(use)
            writes[filename] = serialize_labels([clip_box(o) for o in objects])
            frame_ids[filename] = ids
        if not writes:
            return {"count": 0, "skipped": skipped, "tid": use, "undo_stack": self.track_undo_stack(name)}
        undo = {}
        for filename, content in writes.items():
            _, edit_path = self.label_paths(name, filename)
            undo[filename] = edit_path.read_text(encoding="ascii") if edit_path.is_file() else None
            atomic_write(edit_path, content, encoding="ascii")
        extras_before = {}
        if data and use is not None:
            with STATE_LOCK:
                ov = {**self.track_overrides(name), "next_lane_tid": ov.get("next_lane_tid")}
                for filename, content in writes.items():
                    stem = Path(filename).stem
                    want = self.frame_extras(name, filename, parse_rows(content.splitlines()), frame_ids[filename])
                    if want != ov["extra"].get(stem, []):
                        extras_before[stem] = ov["extra"].get(stem)
                        if want:
                            ov["extra"][stem] = want
                        else:
                            ov["extra"].pop(stem, None)
                self.write_overrides(name, ov)
        label = str(body.get("label") or f"車道線追蹤 {'新線' if not tid else tid}")
        entry = self.push_track_undo(name, label, undo, extras=extras_before)
        if self.jobs().get(name, {}).get("status", "new") == "new":
            self.update_job(name, {"status": "in_progress"})
        return {"count": len(writes), "skipped": skipped, "tid": use, "undo": entry,
                "undo_stack": self.track_undo_stack(name)}

    def run_relabel(self, body):
        name, filename = body.get("package", ""), body.get("file", "")
        if not valid_jpg(filename):
            raise ValueError("Invalid filename")
        info = self.package_paths(name)
        image = self.image_dir(info) / filename
        if not image.is_file():
            raise KeyError("Image not found")
        mode = body.get("mode", "full")
        if mode not in ("full", "region"):
            raise ValueError("mode must be full or region")
        payload = {"image": str(image), "mode": mode, "attempt": max(0, int(body.get("attempt", 0)))}
        if mode == "region":
            region = [min(1.0, max(0.0, float(v))) for v in body.get("region", [])]
            if len(region) != 4 or region[2] <= region[0] or region[3] <= region[1]:
                raise ValueError("region must be [x1, y1, x2, y2] normalized")
            payload["region"] = region
        classes = body.get("classes")
        if classes is not None:
            payload["classes"] = sorted({int(c) for c in classes if int(c) in range(N_CLASSES)})
            if not payload["classes"]:
                raise ValueError("Select at least one class")
        if body.get("conf") is not None:
            payload["conf"] = float(body["conf"])
        if body.get("flip") is not None:
            payload["flip"] = bool(body["flip"])
        reply = self.relabel.request(payload)
        objects = []
        for item in reply.get("objects", []):
            obj = parse_line(item["line"])
            if obj:
                obj["score"] = item.get("score")
                objects.append(obj)
        return {"objects": objects, "params": reply.get("params", {}), "crop": reply.get("crop"),
                "elapsed_ms": reply.get("elapsed_ms"), "device": self.relabel.info.get("device")}

    def complete_car(self, body):
        """Rigid-cuboid completion of hidden car corners (worker + camera calibration)."""
        name, filename = body.get("package", ""), body.get("file", "")
        if not valid_jpg(filename):
            raise ValueError("Invalid filename")
        image = self.image_dir(self.package_paths(name)) / filename
        size = jpeg_size(image) if image.is_file() else None
        if not size:
            raise KeyError("Image not found")
        points = [[float(v) for v in p] for p in body.get("points", [])]
        if len(points) != 17 or any(len(p) != 3 for p in points):
            raise ValueError("points must be 17 [x, y, v] triples")
        box = [float(v) for v in body.get("box") or []]
        payload = {"size": list(size), "points": points, "cls": int(body.get("cls", 0)),
                   "pitch_deg": self.frame_pitch(name, filename)[0]}
        if len(box) == 4:
            payload["box"] = box
        if body.get("fit_only"):  # template ghost for the overlay, nothing is filled
            reply = self.relabel.request({"op": "fit_car", **payload})
            return {"fit": reply.get("fit"), "reason": reply.get("reason"), "pitch_deg": payload["pitch_deg"]}
        reply = self.relabel.request({"op": "complete_car", **payload})
        return {"points": reply["points"], "filled": reply["filled"], "calibrated": reply["calibrated"],
                "template": reply.get("template")}

    # ---------- export ----------
    def export_yolo(self, info, with_images, exclude=(), spec="12"):
        buffer = io.BytesIO()
        split, name = info["split"], info["name"]
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("data.yaml", data_yaml(".", CLASS_NAMES, spec))
            for image in self.images(info):
                rows, _ = self.current_rows(name, image.name)
                text_rows = []
                for row in rows:
                    if not row.strip() or int(row.split(" ", 1)[0]) in exclude:
                        continue
                    exported = export_training_row(row, spec)
                    if exported is not None:
                        text_rows.append(exported)
                text = "".join(row + "\n" for row in text_rows)
                archive.writestr(f"labels/{split}/{name}/{image.stem}.txt", text)
                if with_images:
                    archive.write(image, f"images/{split}/{name}/{image.name}")
        return buffer.getvalue()

    def export_coco(self, info, exclude=(), spec="12"):
        if str(spec).lower() in ("17", "legacy"):
            categories = [{"id": i + 1, "name": n, "supercategory": "road",
                           "keypoints": KEYPOINT_NAMES[n],
                           "skeleton": [[a + 1, b + 1] for a, b in SKELETONS[n]]}
                          for i, n in enumerate(CLASS_NAMES) if i not in exclude]
        else:
            point_names = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                           "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
            excluded_export = {TRAINING_CLASS_MAP[c] for c in exclude if c in TRAINING_CLASS_MAP}
            categories = [{"id": i + 1, "name": n, "supercategory": "road", "keypoints": point_names, "skeleton": []}
                          for i, n in enumerate(TRAINING_CLASS_NAMES) if i not in excluded_export]
        images, annotations = [], []
        for image_id, image in enumerate(self.images(info), 1):
            size = jpeg_size(image) or (0, 0)
            width, height = size
            images.append({"id": image_id, "file_name": f"{info['split']}/{info['name']}/{image.name}",
                           "width": width, "height": height})
            rows, _ = self.current_rows(info["name"], image.name)
            for row in rows:
                if not row.strip() or int(row.split(" ", 1)[0]) in exclude:
                    continue
                fields = (export_training_row(row, spec) or "").split()
                if len(fields) not in (56, 41):
                    continue
                cls = int(fields[0])
                if str(spec).lower() in ("17", "legacy") and cls not in range(N_CLASSES):
                    continue
                cx, cy, bw, bh = map(float, fields[1:5])
                kps, visible = [], 0
                points = [fields[i:i + 3] for i in range(5, len(fields), 3)]
                if str(spec).lower() in ("17", "legacy"):
                    points = points[:CLASS_POINTS[cls]]
                for x, y, v in points:
                    x, y, v = float(x), float(y), int(float(v))
                    kps.extend([round(x * width, 2), round(y * height, 2), int(v)])
                    visible += int(v) > 0
                bbox = [round((cx - bw / 2) * width, 2), round((cy - bh / 2) * height, 2),
                        round(bw * width, 2), round(bh * height, 2)]
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": cls + 1, "bbox": bbox,
                                    "area": round(bbox[2] * bbox[3], 2), "iscrowd": 0,
                                    "keypoints": kps, "num_keypoints": visible})
        data = {"info": {"description": f"Road Data Studio export · {info['name']}",
                         "date_created": now_iso()},
                "images": images, "annotations": annotations, "categories": categories}
        return json.dumps(data, ensure_ascii=False).encode("utf-8")


def data_yaml(path, names, spec="12"):
    return training_data_yaml(path, spec, names)


def valid_jpg(filename):
    return Path(filename).name == filename and filename.lower().endswith(".jpg") and not filename.startswith(".")


def make_handler(viewer: Viewer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RoadDataStudio/2.0"

        def log_message(self, fmt, *args):
            print("[%s] %s" % (self.log_date_time_string(), fmt % args))

        def send_bytes(self, body, content_type, status=200, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status=200):
            self.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                            "application/json; charset=utf-8", status)

        def read_body(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4_000_000:
                raise ValueError("Invalid request size")
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            q = lambda key, default="": query.get(key, [default])[0]
            try:
                if parsed.path == "/api/meta":
                    files = {}
                    for name in ("summary.json", "heading_summary.json", "validation.json"):
                        path = viewer.pose / name
                        if path.is_file():
                            files[name] = read_json(path)
                    jobs = viewer.jobs()
                    packages = [viewer.package_summary(p, jobs) for p in viewer.packages(refresh=True)]
                    audit = viewer.audit
                    return self.send_json({"root": str(viewer.root), "pose_root": str(viewer.pose),
                                           "packages": packages, "reports": files,
                                           "keypoint_names": KEYPOINT_NAMES,
                                           "class_names": CLASS_NAMES,
                                           "paired_batches": len(audit.get("paired_batches", [])),
                                           "unpaired_can": audit.get("unpaired_can", []),
                                           "ignored": audit.get("ignored", []),
                                           "relabel": viewer.relabel.status(),
                                           "camera": viewer.camera()})
                if parsed.path == "/api/relabel/status":
                    return self.send_json(viewer.relabel.status())
                if parsed.path == "/api/export-dataset":
                    return self.send_json(viewer.exporter.status())
                if parsed.path == "/api/autolabel":
                    output = Path(q("output") or str(viewer.root))
                    source = q("source") or viewer.audit.get("source", "")
                    data = viewer.autolabel.status()
                    data.update(output=str(output), source=source,
                                progress=pipeline_progress(output), busy=pipeline_busy(output))
                    return self.send_json(data)
                if parsed.path == "/api/autolabel/source":
                    source, output = Path(q("source")), Path(q("output") or str(viewer.root))
                    built = pipeline_progress(output)["packages"]
                    pkgs = source_packages(source)
                    for item in pkgs:
                        item["done"] = built.get(item["package"], [])
                    return self.send_json({"source": str(source), "has_compress": (source / "compress").is_dir(),
                                           "packages": pkgs})
                if parsed.path == "/api/retrack":
                    return self.send_json(viewer.retrack(q("package")))
                if parsed.path == "/api/track-report":
                    return self.send_json(viewer.track_report(q("package")))
                if parsed.path == "/api/track-undo":
                    return self.send_json({"undo_stack": viewer.track_undo_stack(q("package"))})
                if parsed.path == "/api/track-gaps":
                    return self.send_json({"candidates": viewer.gap_candidates(q("package"), q("file"))})
                if parsed.path == "/api/fs":
                    return self.send_json(list_dirs(q("path")))
                if parsed.path == "/api/frames":
                    name = q("package")
                    info = viewer.package_paths(name)
                    can = viewer.can_context(name)
                    review = viewer.review(name)
                    keys = viewer.keyframes(info)
                    issues = {}
                    for issue in review["issues"]:
                        if not issue.get("resolved"):
                            issues[issue["file"]] = issues.get(issue["file"], 0) + 1
                    result = []
                    for image, (n_objs, counts, edited) in zip(viewer.images(info), viewer.frame_counts(info)):
                        c = can.get(image.name, {})
                        state = c.get("vehicle_state", {})
                        result.append({"file": image.name, "objects": n_objs, "classes": list(counts),
                                       "edited": edited, "key": keys.get(image.name, ""),
                                       "review": review["frames"].get(image.name, {}).get("status", ""),
                                       "issues": issues.get(image.name, 0),
                                       "time_utc_ns": c.get("source_utc_ns"),
                                       "delta_ms": c.get("delta_ms"),
                                       "speed_kph": state.get("vehicle_speed_kph_raw"),
                                       "yaw_rate": state.get("yaw_rate_degps"),
                                       "steering_deg": state.get("steering_wheel_angle_deg"),
                                       "gear": state.get("gear")})
                    jobs = viewer.jobs()
                    return self.send_json({"package": viewer.package_summary(info, jobs), "frames": result})
                if parsed.path == "/api/frame":
                    name, filename = q("package"), q("file")
                    info = viewer.package_paths(name)
                    if not valid_jpg(filename):
                        return self.send_json({"error": "Invalid filename"}, 400)
                    if not (viewer.image_dir(info) / filename).is_file():
                        return self.send_json({"error": "Image not found"}, 404)
                    objects, edited = viewer.current_objects(name, filename)
                    tids = viewer.frame_track_ids(name, filename, objects, edited)
                    return self.send_json({"file": filename, "objects": objects,
                                           "is_override": edited,
                                           "has_original": viewer.original_rows(name, filename) is not None,
                                           "track_ids": tids,
                                           "tracks": viewer.track_summary(name, tids or []),
                                           "pitch": dict(zip(("offset_deg", "source"),
                                                             viewer.frame_pitch(name, filename))),
                                           "can": viewer.can_context(name).get(filename, {})})
                if parsed.path == "/api/review":
                    return self.send_json(viewer.review(q("package")))
                if parsed.path == "/api/image":
                    name, filename = q("package"), q("file")
                    info = viewer.package_paths(name)
                    if not valid_jpg(filename):
                        return self.send_json({"error": "Invalid filename"}, 400)
                    image = viewer.image_dir(info) / filename
                    if not image.is_file():
                        return self.send_json({"error": "Image not found"}, 404)
                    # Raw frames never change in place: let the browser keep them (prefetch in
                    # index.html relies on this) and answer revalidation with 304.
                    st = image.stat()
                    etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
                    headers = {"ETag": etag, "Cache-Control": "private, max-age=86400",
                               "Last-Modified": self.date_time_string(int(st.st_mtime))}
                    if etag in self.headers.get("If-None-Match", ""):
                        self.send_response(304)
                        for key, value in headers.items():
                            self.send_header(key, value)
                        self.end_headers()
                        return
                    body = image.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == "/api/export":
                    info = viewer.package_paths(q("package"))
                    fmt = q("format", "yolo")
                    exclude = {int(c) for c in q("exclude").split(",") if c.strip().isdigit()}
                    spec = q("spec", "12")
                    if fmt == "coco":
                        body, ctype, ext = viewer.export_coco(info, exclude, spec), "application/json", "coco.json"
                    elif fmt == "yolo":
                        body = viewer.export_yolo(info, q("images") == "1", exclude, spec)
                        ctype, ext = "application/zip", "yolo.zip"
                    else:
                        return self.send_json({"error": "Unknown format"}, 400)
                    filename = f"{info['name']}_{ext}"
                    return self.send_bytes(body, ctype, extra={
                        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})
                if parsed.path in ("/", "/index.html"):
                    body = (APP_DIR / "index.html").read_bytes()
                    return self.send_bytes(body, "text/html; charset=utf-8")
                return self.send_json({"error": "Not found"}, 404)
            except KeyError as exc:
                return self.send_json({"error": str(exc)}, 404)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                return self.send_json({"error": str(exc)}, 500)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                data = self.read_body()
                if parsed.path == "/api/save-frame":
                    return self.send_json(viewer.save_frame(data))
                if parsed.path == "/api/relabel":
                    return self.send_json(viewer.run_relabel(data))
                if parsed.path == "/api/follow-car":
                    return self.send_json(viewer.follow_car(data))
                if parsed.path == "/api/lane-track":
                    return self.send_json(viewer.lane_track(data))
                if parsed.path == "/api/lane-apply":
                    return self.send_json(viewer.lane_apply(data))
                if parsed.path == "/api/relabel/start":
                    return self.send_json(viewer.relabel.start())
                if parsed.path == "/api/relabel/stop":
                    return self.send_json(viewer.relabel.stop())
                if parsed.path == "/api/export-dataset":
                    return self.send_json(viewer.exporter.start(data))
                if parsed.path == "/api/autolabel/jobs":
                    return self.send_json(viewer.autolabel.add(data))
                if parsed.path == "/api/autolabel/cancel":
                    return self.send_json(viewer.autolabel.cancel(data.get("id", "")))
                if parsed.path == "/api/track-op":
                    return self.send_json(viewer.track_op(data))
                if parsed.path == "/api/retrack/apply":
                    return self.send_json(viewer.retrack_apply(data))
                if parsed.path == "/api/track-undo":
                    return self.send_json(viewer.track_undo(data))
                if parsed.path == "/api/complete-car":
                    return self.send_json(viewer.complete_car(data))
                if parsed.path == "/api/job":
                    return self.send_json(viewer.update_job(data.get("package", ""), data))
                if parsed.path == "/api/review":
                    return self.send_json(viewer.update_review(data.get("package", ""), data))
                return self.send_json({"error": "Not found"}, 404)
            except KeyError as exc:
                return self.send_json({"error": str(exc)}, 404)
            except RuntimeError as exc:
                return self.send_json({"error": str(exc), "relabel": viewer.relabel.status()}, 503)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                return self.send_json({"error": str(exc)}, 400)

        def do_DELETE(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/save-frame":
                return self.send_json({"error": "Not found"}, 404)
            query = parse_qs(parsed.query)
            name = query.get("package", [""])[0]
            filename = query.get("file", [""])[0]
            try:
                if not valid_jpg(filename):
                    return self.send_json({"error": "Invalid filename"}, 400)
                original, edited = viewer.label_paths(name, filename)
                if edited.is_file():
                    edited.unlink()
                if Path(filename).stem in viewer.ledger(name):
                    viewer.write_ledger(name, {Path(filename).stem: None})
                return self.send_json({"restored": True,
                                       "has_original": viewer.original_rows(name, filename) is not None})
            except KeyError as exc:
                return self.send_json({"error": str(exc)}, 404)
            except OSError as exc:
                return self.send_json({"error": str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="dataset1116_finish folder containing pose_dataset and recording_audit.json")
    parser.add_argument("--host", default="127.0.0.1", help="defaults to local-only access")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true", help="open the local viewer URL")
    parser.add_argument("--relabel-python", help="interpreter with torch/ultralytics/opencv for re-run auto label "
                        "(default: ROAD_RELABEL_PYTHON, road_data_pipeline/.venv, D:\\SummerLab\\.venv-cuda, this Python)")
    parser.add_argument("--no-relabel", action="store_true", help="disable re-run auto label entirely")
    parser.add_argument("--preload-relabel", action="store_true",
                        help="load the re-run auto label models at startup (default: when turned on in the page)")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not (root / "pose_dataset").is_dir():
        parser.error(f"pose_dataset not found under {root}")
    relabel = RelabelWorker(args.relabel_python, enabled=not args.no_relabel, preload=args.preload_relabel)
    viewer = Viewer(root, relabel)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(viewer))
    print(f"Road Data Studio: http://{args.host}:{args.port}")
    print(f"Dataset root: {viewer.root}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        webbrowser.open(f"http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        server.server_close()
        relabel.close()


if __name__ == "__main__":
    main()
