"""Append people the old person stage missed to an existing pose dataset (person_stage.py).

Only appends class-1 rows: a detected person is added when no existing class-1
row overlaps it (IoU >= .3). Existing rows are never changed. Every appended line
is recorded in person_reports/<package>.json, so --revert removes exactly those.
web_edits/ (viewer overrides) is never touched. Resumable per package.

    python legacy/add_missing_persons.py <pose_dataset> [--device mps] [--packages ...] [--limit-frames N]
    python legacy/add_missing_persons.py <pose_dataset> --revert
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent.parent  # road_data_pipeline/ (this file lives in legacy/)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(os.environ.get("ROAD_POSE_PROJECT", str(HERE / "pose_project"))) / "src"))

import cv2
import numpy as np
import torch

import person_stage
from train_occluded_skeleton import Completer

MARKERS = "person_reports"
BATCH = 8
COMPLETER = Path(os.environ.get("ROAD_COMPLETER", str(HERE / "models" / "checkpoint.pt")))


def label_line(box, points, w, h):
    x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
    if x2 <= x1 or y2 <= y1:
        return None
    fields = ["1", *(f"{v:.7f}" for v in [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h])]
    for x, y, v in points:
        fields.extend([f"{x / w:.7f}", f"{y / h:.7f}", str(int(v))] if v else ["0", "0", "0"])
    return " ".join(fields)


def existing_people(lines, w, h):
    boxes = []
    for line in lines:
        v = line.split()
        if v and v[0] == "1":
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, float).reshape(-1, 4)


def write_text(path, text):
    tmp = path.with_suffix(".person.tmp")
    tmp.write_text(text, encoding="ascii")
    tmp.replace(path)


def process_batch(stage, batch, appended, counts):
    found = stage([image for _, image in batch])
    for (label, image), people in zip(batch, found, strict=True):
        h, w = image.shape[:2]
        lines = label.read_text(encoding="ascii").splitlines()
        have = existing_people(lines, w, h)
        new = []
        for person in people:
            counts["detected"] += 1
            if len(have) and person_stage.box_iou(person["box"], have).max() >= .3:
                counts["already_labeled"] += 1
                continue
            line = label_line(person["box"], person["points"], w, h)
            if line:
                new.append(line)
                have = np.vstack([have, person["box"][None]])
                counts[f"added_{person['source']}"] += 1
        if new:
            write_text(label, "".join(l + "\n" for l in lines + new))
            appended[label.name] = new


def run_package(root, name, split, stage, limit=None):
    marker = root / MARKERS / f"{name}.json"
    if marker.exists():
        report = json.loads(marker.read_text())
        if report.get("version") == person_stage.VERSION and not limit:
            return report, True
    labels = sorted(p for p in (root / "labels" / split / name).glob("*.txt") if not p.name.startswith("._"))
    if limit:
        labels = labels[:limit]
    appended, counts, batch = {}, Counter(), []
    for label in labels:
        image = cv2.imread(str(root / "images" / split / name / (label.stem + ".jpg")))
        if image is None:
            counts["unreadable"] += 1
            continue
        batch.append((label, image))
        if len(batch) == BATCH:
            process_batch(stage, batch, appended, counts)
            batch.clear()
    if batch:
        process_batch(stage, batch, appended, counts)
    report = {"package": name, "split": split, "version": person_stage.VERSION, "frames": len(labels),
              "counts": dict(counts), "appended": appended,
              "models": [str(person_stage.DETECTOR.name), str(person_stage.POSE.name)]}
    marker.parent.mkdir(exist_ok=True)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(report), encoding="utf-8")
    tmp.replace(marker)
    return report, False


def revert(root, plan):
    counts = Counter()
    for name, split in plan.items():
        marker = root / MARKERS / f"{name}.json"
        if not marker.exists():
            continue
        report = json.loads(marker.read_text())
        for file, added in report["appended"].items():
            label = root / "labels" / split / name / file
            lines = label.read_text(encoding="ascii").splitlines()
            for line in added:
                if line in lines:
                    lines.remove(line)
                    counts["removed"] += 1
            write_text(label, "".join(l + "\n" for l in lines))
        marker.unlink()
    print("reverted", dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--packages", nargs="*")
    parser.add_argument("--limit-frames", type=int, help="test run on the first N frames (marker not reused)")
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    root = args.dataset
    plan = json.loads((root / "split_plan.json").read_text())
    if args.packages:
        plan = {k: v for k, v in plan.items() if k in args.packages}
    if args.revert:
        return revert(root, plan)
    completer = Completer().cpu().eval()
    completer.load_state_dict(torch.load(COMPLETER, weights_only=True, map_location="cpu"))
    stage = person_stage.PersonStage(completer, args.device)
    totals, start = Counter(), time.time()
    for i, (name, split) in enumerate(plan.items(), 1):
        report, cached = run_package(root, name, split, stage, args.limit_frames)
        totals.update(report["counts"])
        print(f"[{i}/{len(plan)}] {name}: {'cached ' if cached else ''}{report['counts']} "
              f"({time.time() - start:.0f}s)", flush=True)
    if not args.limit_frames:
        (root / "person_summary.json").write_text(json.dumps(dict(totals), indent=2), encoding="utf-8")
    print(dict(totals))


if __name__ == "__main__":
    main()
