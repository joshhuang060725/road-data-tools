"""Render camera view (with projected road grid) next to a bird's-eye view of world objects.

    python tools/preview_world.py <pose_dataset> <package> [--frames N] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # road_data_pipeline/

import camera_model
import label_store
from add_world_positions import DEFAULT_CALIBRATION

COLORS = {"car": (0, 215, 255), "person": (255, 160, 0), "roadlane": (255, 0, 255), "traffic_sign": (255, 255, 255),
          "truck": (0, 90, 255), "motorcycle": (200, 120, 255)}
RIGID_EDGES = ((0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (8, 9), (10, 11), (8, 10), (9, 11),
               (0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (7, 11))
BEV_W, BEV_H, X_RANGE, Z_RANGE = 600, 1080, 15.0, 60.0


def bev_px(xz):
    xz = np.asarray(xz, float).reshape(-1, 2)
    return np.c_[(xz[:, 0] / X_RANGE + 1) * BEV_W / 2, BEV_H - xz[:, 1] / Z_RANGE * BEV_H].round().astype(int)


def draw_grid(image, cam):
    for z in range(5, 61, 5):
        xs = np.linspace(-12, 12, 49)
        px, ok = cam.project(np.c_[xs, np.zeros_like(xs), np.full_like(xs, z)])
        pts = px[ok].round().astype(int)
        cv2.polylines(image, [pts], False, (90, 255, 90), 1, cv2.LINE_AA)
        if ok.any():
            cv2.putText(image, f"{z}m", tuple(pts[len(pts) // 2] + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, .5, (90, 255, 90), 1)
    for x in (-5.25, -1.75, 1.75, 5.25):
        zs = np.linspace(3, 60, 60)
        px, ok = cam.project(np.c_[np.full_like(zs, x), np.zeros_like(zs), zs])
        cv2.polylines(image, [px[ok].round().astype(int)], False, (90, 255, 90), 1, cv2.LINE_AA)


def render(root, split, package, row, cam):
    image = cv2.imread(str(label_store.image_dir(root, package) / row["file"]))
    h, w = image.shape[:2]
    draw_grid(image, cam)
    bev = np.full((BEV_H, BEV_W, 3), 30, np.uint8)
    for z in range(5, 61, 5):
        y = bev_px([[0, z]])[0, 1]
        cv2.line(bev, (0, y), (BEV_W, y), (60, 60, 60), 1)
        cv2.putText(bev, f"{z}m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, .45, (150, 150, 150), 1)
    for x in (-5.25, -1.75, 1.75, 5.25):
        cv2.line(bev, tuple(bev_px([[x, 0]])[0]), tuple(bev_px([[x, Z_RANGE]])[0]), (60, 60, 60), 1)
    cv2.circle(bev, tuple(bev_px([[0, 0]])[0]), 6, (255, 255, 255), -1)
    lines = label_store.read_labels(label_store.label_path(root, split, package))[row["file"]]
    for line, obj in zip(lines, row["objects"], strict=True):
        v = np.array(line.split(), float)
        color = COLORS[obj["cls"]]
        cx, cy, bw, bh = v[1:5] * [w, h, w, h]
        cv2.rectangle(image, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), color, 2)
        pts = v[5:].reshape(17, 3)
        for k, (x, y, vis) in enumerate(pts):
            if vis:
                cv2.circle(image, (int(x * w), int(y * h)), 4 if obj["cls"] != "car" or k >= 4 else 6,
                           (0, 0, 255) if obj["cls"] == "car" and k < 4 else color, -1)
        if obj["status"] != "ok":
            continue
        if obj["cls"] == "car":
            fp = bev_px(obj["footprint_xz"])
            cv2.polylines(bev, [fp], True, color, 2)
            cv2.arrowedLine(bev, tuple(fp[[2, 3]].mean(0).astype(int)), tuple(fp[[0, 1]].mean(0).astype(int)),
                            (0, 0, 255), 2, tipLength=.3)
            wire, ok = cam.project(np.array(obj["keypoints_xyz"]))
            if ok.all():
                wire = wire.round().astype(int)
                for a, b in RIGID_EDGES:
                    cv2.line(image, tuple(wire[a]), tuple(wire[b]), (0, 255, 0), 2, cv2.LINE_AA)
            label_text = f"{obj['distance_m']:.1f}m {obj['length_m']:.1f}x{obj['width_m']:.1f}x{obj['height_m']:.1f}"
            cv2.putText(image, label_text, (int(cx - bw / 2), int(cy - bh / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        elif obj["cls"] == "person":
            p = bev_px([[obj["centre_xyz"][0], obj["centre_xyz"][2]]])[0]
            cv2.circle(bev, tuple(p), 5, color, -1)
            cv2.putText(image, f"{obj['distance_m']:.1f}m h{obj['height_m']:.2f}",
                        (int(cx - bw / 2), int(cy - bh / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        elif obj["cls"] == "roadlane":
            cv2.polylines(bev, [bev_px(obj["polyline_xz"])], False, color, 2)
    return np.hstack([image, cv2.resize(bev, (BEV_W * h // BEV_H, h))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("package")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    split = json.loads((args.dataset / "split_plan.json").read_text())[args.package]
    rows = [json.loads(l) for l in (args.dataset / "world" / split / f"{args.package}.jsonl").read_text().splitlines()]
    out = args.out or args.dataset / "world_previews"
    out.mkdir(parents=True, exist_ok=True)
    cam = None
    for i in np.linspace(0, len(rows) - 1, min(args.frames, len(rows))).round().astype(int):
        row = rows[i]
        if cam is None:
            probe = cv2.imread(str(label_store.image_dir(args.dataset, args.package) / row["file"]))
            cam = camera_model.load(args.calibration, probe.shape[1], probe.shape[0])
        target = out / f"{args.package}_{Path(row['file']).stem}.jpg"
        cv2.imwrite(str(target), render(args.dataset, split, args.package, row, cam), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(target)


if __name__ == "__main__":
    main()
