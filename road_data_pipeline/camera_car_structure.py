"""Run the archived 512x288 car-keypoint ONNX on indexed camera recordings.

Writes per-frame JSONL in original image pixels and a preview of the most
confident complete structure. Requires numpy and opencv-python.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


MODEL = (Path(__file__).absolute().parents[2] / "Archived_Relics/ADAS-Keypoint-main/"
         "ADAS-Keypoint-main/weight/pose/carkeypoint-20251209-StableDiffusion-Rep-9_4GFlops.onnx")
IDS = (3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15)
EDGES = ((3,4),(5,6),(4,6),(3,5),(12,13),(14,15),(12,14),(13,15),
         (3,7),(4,8),(5,9),(6,10),(12,7),(13,8),(14,9),(15,10),
         (7,8),(9,10),(7,9),(8,10))


def heading_in_image(points):
    """Project the bottom-face longitudinal axis in original image pixels."""
    base = {p["id"]: p for p in points if p["drawn"]}
    if not all(i in base for i in (3, 4, 5, 6)):
        return {"status": "missing_base_point"}

    def midpoint(a, b):
        return [(a[k] + b[k]) / 2 for k in ("x", "y")]

    front = midpoint(base[3], base[4])
    rear = midpoint(base[5], base[6])
    dx, dy = front[0] - rear[0], front[1] - rear[1]
    distance = math.hypot(dx, dy)
    axis = dict(front_px=front, rear_px=rear,
                center_px=[(f+r)/2 for f,r in zip(front,rear)])
    if distance < 4:
        return dict(status="short_projection", **axis)
    return dict(status="ok", **axis, unit_xy=[dx/distance, dy/distance],
                angle_deg_clockwise_from_right=math.degrees(math.atan2(dy, dx)))


def road_outputs(net, image):
    h, w = image.shape[:2]
    scale = min(512/w, 288/h)
    rw, rh = round(w*scale), round(h*scale)
    left, top = (512-rw)//2, (288-rh)//2
    canvas = np.full((288,512,3), 114, np.uint8)
    canvas[top:top+rh, left:left+rw] = cv2.resize(image, (rw,rh))
    net.setInput(cv2.dnn.blobFromImage(canvas, 1/255, swapRB=True))
    rows = net.forward()[0].T
    if rows.shape[1] != 56:
        raise ValueError("Expected 4 box values, 7 class scores and 15 point triples")
    return rows, (left, top, rw, rh)


def cars_in_frame(net, image, outputs=None, conf=.25):
    h,w = image.shape[:2]
    rows, (left,top,rw,rh) = outputs if outputs is not None else road_outputs(net,image)
    classes = rows[:,4:11]
    rows = rows[(classes.argmax(axis=1) == 1) & (classes[:,1] > conf)]
    boxes, scores = [], []
    for row in rows:
        cx, cy, bw, bh = row[:4]
        boxes.append([float(cx-bw/2), float(cy-bh/2), float(bw), float(bh)])
        scores.append(float(row[5]))
    cars = []
    for idx in np.asarray(cv2.dnn.NMSBoxes(boxes, scores, conf, .45)).flatten():
        x,y,bw,bh = boxes[idx]
        points = []
        for point_id in IDS:
            # draw_car_cuboid maps skeleton label 3 to raw model slot 0.
            slot = point_id - 3
            px,py,confidence = rows[idx,11:].reshape(15,3)[slot]
            px, py = float((px-left)*w/rw), float((py-top)*h/rh)
            points.append(dict(id=point_id, model_slot=slot, x=round(px,2), y=round(py,2),
                               confidence=float(confidence),
                               drawn=bool(confidence > .5 and 0 <= px < w and 0 <= py < h)))
        corners = [(x-left)*w/rw,(y-top)*h/rh,(x+bw-left)*w/rw,(y+bh-top)*h/rh]
        cars.append(dict(score=scores[idx], box_xyxy=corners, points=points,
                         heading=heading_in_image(points)))
    return cars


def render(image, cars):
    for car in cars:
        pts = {p["id"]:(round(p["x"]),round(p["y"])) for p in car["points"] if p["drawn"]}
        for a,b in EDGES:
            if a in pts and b in pts:
                cv2.line(image,pts[a],pts[b],(45,220,255),2,cv2.LINE_AA)
        for xy in pts.values():
            cv2.circle(image,xy,3,(35,35,35),-1,cv2.LINE_AA)
            cv2.circle(image,xy,2,(255,255,255),-1,cv2.LINE_AA)
        axis = car["heading"]
        if axis["status"] == "ok":
            front = np.array(axis["front_px"])
            rear = tuple(round(v) for v in axis["rear_px"])
            direction = np.array(axis["unit_xy"])
            tip = tuple(np.rint(front + 14*direction).astype(int))
            for color, thickness in (((22,35,35),5), ((195,255,55),3)):
                cv2.arrowedLine(image,rear,tip,color,thickness,cv2.LINE_AA,
                                tipLength=min(.4, 10/math.dist(rear,tip)))
            for xy in (rear,tuple(np.rint(front).astype(int))):
                cv2.circle(image,xy,3,(22,35,35),-1,cv2.LINE_AA)
                cv2.circle(image,xy,2,(195,255,55),-1,cv2.LINE_AA)
    return image


def run(root, output, per_package):
    if (root / "camera_staging").is_dir():
        root = root / "camera_staging"
    indices = sorted(root.glob("*/frames.jsonl")) or list(root.glob("frames.jsonl"))
    if not indices:
        raise ValueError("No frames.jsonl found")
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    output.mkdir(parents=True, exist_ok=True)
    counts = dict(index_files=len(indices), selected=0, readable=0, frames_with_cars=0,
                  cars=0, cars_with_12_drawn=0)
    best = (-1, -1)
    preview = None
    with (output / "frames.jsonl").open("w", encoding="utf-8") as out:
        for index in indices:
            rows = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
            if per_package and len(rows) > per_package:
                rows = [rows[int((i+.5)*len(rows)/per_package)] for i in range(per_package)]
            for row in rows:
                path = index.parent / row["file"]
                result = dict(source=str(path), time_utc_ns=row["source_utc_ns"], cars=[])
                counts["selected"] += 1
                image = cv2.imread(str(path))
                if image is None:
                    result["error"] = "unreadable image"
                else:
                    counts["readable"] += 1
                    cars = cars_in_frame(net,image)
                    result["cars"] = cars
                    counts["frames_with_cars"] += bool(cars)
                    counts["cars"] += len(cars)
                    for car in cars:
                        n = sum(p["drawn"] for p in car["points"])
                        counts["cars_with_12_drawn"] += n == 12
                        rank = (n, car["score"])
                        if rank > best:
                            best = rank
                            preview = (image.copy(),result)
                out.write(json.dumps(result)+"\n")
    if preview:
        image, record = preview
        if not cv2.imwrite(str(output/"preview.jpg"),render(image,record["cars"])):
            raise OSError("Could not save preview")
        counts["preview_source"] = record["source"]
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--per-package",type=int,default=3,help="evenly spaced samples per package; 0 for all")
    args = parser.parse_args()
    if args.per_package < 0:
        parser.error("--per-package must be nonnegative")
    run(args.root,args.output,args.per_package)
