"""Tag trucks/buses (class 4) and add motorcycles/bicycles (class 5) to a finished pose dataset.

Runs after add_vehicle_heading.py: class-0 cars whose box matches a COCO truck/bus
detection (yolo11n, IoU >= .5, one-to-one) become class 4 and keep their 12 points and
heading midpoints; motorcycle/bicycle detections that overlap no existing vehicle are
appended as box-only class-5 rows. Only the plain detector runs, so an existing dataset
can be migrated without re-running the car/person teachers. Per-package markers in
vehicle_type_reports/ make it resumable; re-running a half-done package is safe
(retagged cars are no longer class 0, motorcycles already present are skipped).

    python legacy/add_vehicle_types.py <pose_dataset> [--workers 3] [--device mps]
    python legacy/add_vehicle_types.py <pose_dataset> --revert   # 4 -> 0, drop class 5

web_edits/ (viewer overrides) are never touched.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent.parent  # road_data_pipeline/ (this file lives in legacy/)
sys.path.insert(0, str(HERE))
if not os.environ.get("ROAD_MODEL_DIR") and (HERE / "models").is_dir():
    os.environ["ROAD_MODEL_DIR"] = str(HERE / "models")
if not os.environ.get("ROAD_POSE_PROJECT") and (HERE / "pose_project").is_dir():
    os.environ["ROAD_POSE_PROJECT"] = str(HERE / "pose_project")

import cv2
import numpy as np

import build_vehicle_person_pose as teacher

MARKERS = "vehicle_type_reports"
BATCH = 16
DATA_YAML = ("path: {path}\ntrain: images/train\nval: images/val\n"
             "names: {{{names}}}\nkpt_shape: [17, 3]\n")


def init_detector(threads, device):
    import torch
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    teacher.tensor_device = device
    teacher.vehicle_model()


def write_text(path, text):
    tmp = path.with_suffix(".vtype.tmp")
    tmp.write_text(text, encoding="ascii")
    tmp.replace(path)


def rows_of(lines, w, h):
    classes, boxes = [], []
    for line in lines:
        v = line.split()
        cx, cy, bw, bh = (float(x) for x in v[1:5])
        classes.append(int(v[0]))
        boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return classes, boxes


def tag_batch(batch, counts):
    images = [image for _, _, image in batch]
    for (label, lines, image), detections in zip(batch, teacher.detect_vehicles(images), strict=True):
        h, w = image.shape[:2]
        retag, added = teacher.vehicle_type_changes(*rows_of(lines, w, h), detections)
        for i in retag:
            lines[i] = "4" + lines[i][1:]
        for box, _ in added:
            line = teacher.label_line(5, box, np.zeros((17,3)), w, h)
            if line:
                lines.append(line)
                counts["motorcycle"] += 1
        counts["truck"] += len(retag)
        counts["images"] += 1
        if retag or added:
            write_text(label, "".join(line+"\n" for line in lines))
            counts["changed_files"] += 1


def tag_package(job):
    root, split, name = job
    marker = root/MARKERS/(name+".json")
    if marker.exists():
        return json.loads(marker.read_text())
    counts, batch = Counter(), []
    for label in sorted((root/"labels"/split/name).glob("*.txt")):
        if label.name.startswith("._"):
            continue
        image = cv2.imdecode(np.fromfile(root/"images"/split/name/(label.stem+".jpg"), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            counts["unreadable"] += 1
            continue
        lines = [l for l in label.read_text(encoding="ascii").splitlines() if l.strip()]
        batch.append((label, lines, image))
        if len(batch) == BATCH:
            tag_batch(batch, counts)
            batch.clear()
    if batch:
        tag_batch(batch, counts)
    report = dict(package=name, split=split, **counts)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(report), encoding="utf8")
    tmp.replace(marker)
    return report


def write_yaml(root, names):
    text = DATA_YAML.format(path=root.as_posix(), names=", ".join(f"{i}: {n}" for i, n in enumerate(names)))
    (root/"data.yaml").write_text(text, encoding="utf8")


def revert(root, plan):
    counts = Counter()
    for name, split in plan.items():
        for label in (root/"labels"/split/name).glob("*.txt"):
            if label.name.startswith("._"):
                continue
            lines = label.read_text(encoding="ascii").splitlines()
            kept = ["0"+l[1:] if l.startswith("4 ") else l for l in lines if not l.startswith("5 ")]
            if kept != lines:
                counts["truck"] += sum(l.startswith("4 ") for l in lines)
                counts["motorcycle"] += sum(l.startswith("5 ") for l in lines)
                write_text(label, "".join(l+"\n" for l in kept))
        (root/MARKERS/(name+".json")).unlink(missing_ok=True)
    if len(plan) == len(json.loads((root/"split_plan.json").read_text())):
        (root/"vehicle_type_summary.json").unlink(missing_ok=True)
        write_yaml(root, teacher.CLASS_NAMES[:4])
    print("reverted", dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="mps" if sys.platform == "darwin" else "cpu")
    parser.add_argument("--packages", nargs="*", help="limit to these package names")
    parser.add_argument("--revert", action="store_true", help="undo: class 4 -> 0, remove class 5 rows")
    args = parser.parse_args()
    root = args.dataset.absolute()
    plan = json.loads((root/"split_plan.json").read_text())
    if args.packages:
        plan = {k: v for k, v in plan.items() if k in set(args.packages)}
    if args.revert:
        return revert(root, plan)
    (root/MARKERS).mkdir(exist_ok=True)
    jobs = [(root, split, name) for name, split in plan.items() if (root/"labels"/split/name).is_dir()]
    totals, done = Counter(), 0
    with ProcessPoolExecutor(args.workers, initializer=init_detector, initargs=(args.threads, args.device)) as pool:
        for report in pool.map(tag_package, jobs):
            done += 1
            totals.update({k: v for k, v in report.items() if isinstance(v, int)})
            print(f"[{done}/{len(jobs)}] {report['package']}: truck {report.get('truck',0)}, "
                  f"motorcycle {report.get('motorcycle',0)}", flush=True)
    detector = teacher.VEHICLE_DETECTOR if teacher.VEHICLE_DETECTOR.is_file() else teacher.PERSON_DETECTOR
    summary = dict(totals, packages=len(jobs), detector=str(detector),
                   mapping={"truck": ["truck", "bus"], "motorcycle": ["motorcycle", "bicycle"]})
    (root/"vehicle_type_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    write_yaml(root, teacher.CLASS_NAMES)
    print(dict(totals))


if __name__ == "__main__":
    main()
