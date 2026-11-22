"""Generate YOLO pose labels for every camera JPEG, stored packed via label_store.

Per frame: car-keypoint teacher (cars, lanes, signs) + detector-first person stage
(person_stage.py: yolo11n detector -> crop & zoom -> yolo11m-pose -> 3D height filter)
+ vehicle types (yolo11x: truck/bus retag cars to class 4, motorcycles/bicycles added
as class 5). Images are not copied: packages/<pkg>.json "image_dir" points at the raw
package folder; labels go to labels/<split>/<pkg>.txt (label_store format).
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from camera_car_structure import IDS, cars_in_frame, road_outputs
import label_store
import person_stage

HERE = Path(__file__).resolve().parent
POSE_PROJECT = Path(os.environ.get("ROAD_POSE_PROJECT", str(HERE / "pose_project")))
sys.path.insert(0, str(POSE_PROJECT / "src"))
from train_occluded_skeleton import Completer

MODEL_DIR = Path(os.environ.get("ROAD_MODEL_DIR", str(HERE / "models")))
CAR_MODEL = Path(os.environ.get("ROAD_CAR_MODEL", str(MODEL_DIR / "carkeypoint-20251209-StableDiffusion-Rep-9_4GFlops.onnx")))
PERSON_MODEL = Path(os.environ.get("ROAD_PERSON_CROP_POSE", str(MODEL_DIR / "yolo11m-pose.pt")))
PERSON_DETECTOR = Path(os.environ.get("ROAD_PERSON_DETECTOR", str(MODEL_DIR / "yolo11n.pt")))
FRAME_PROGRESS_EVERY = 100  # frames between in-package progress lines (run_pipeline sets ROAD_FRAME_PROGRESS)
ANNOTATION_VERSION = 4  # 4: packed labels, person_stage, vehicle types in the build
COMPLETER = Path(os.environ.get("ROAD_COMPLETER", str(MODEL_DIR / "checkpoint.pt")))
# Vehicle typing uses the larger COCO detector: on 400 dataset frames yolo11n called
# many SUVs/minivans "truck"; yolo11x was ~80-85% correct and found more trucks.
VEHICLE_DETECTOR = Path(os.environ.get("ROAD_VEHICLE_DETECTOR", str(MODEL_DIR / "yolo11x.pt")))
vehicle_detector = None


def vehicle_model():
    """Lazily load the vehicle-type detector (falls back to the person detector's yolo11n)."""
    global vehicle_detector
    if vehicle_detector is None:
        path = VEHICLE_DETECTOR
        if not path.is_file():
            print(f"vehicle detector {path} not found; falling back to {PERSON_DETECTOR} "
                  "(lower truck precision)", file=sys.stderr)
            path = PERSON_DETECTOR
        vehicle_detector = YOLO(str(path))
        vehicle_detector.source_path = str(path)
    return vehicle_detector


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    tmp.replace(path)


def init_teachers(threads, device="cpu"):
    global car_net, people, completer, tensor_device
    tensor_device = device
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    car_net = cv2.dnn.readNetFromONNX(str(CAR_MODEL))
    completer = Completer().cpu().eval()
    completer.load_state_dict(torch.load(COMPLETER, weights_only=True, map_location="cpu"))
    people = person_stage.PersonStage(completer, device, detector=PERSON_DETECTOR, pose=PERSON_MODEL)
    vehicle_model()


def label_line(cls, box, points, w, h):
    x1, y1, x2, y2 = np.clip(box, [0,0,0,0], [w,h,w,h])
    if x2 <= x1 or y2 <= y1:
        return None
    bbox = [(x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h]
    fields = [str(cls), *(f"{v:.7f}" for v in bbox)]
    for x, y, v in points:
        fields.extend([f"{x/w:.7f}", f"{y/h:.7f}", str(int(v))] if v else ["0","0","0"])
    return " ".join(fields)


def road_markings(outputs, w, h, conf=.25):
    rows,(left,top,rw,rh) = outputs
    scores = rows[:,4:11]
    classes = scores.argmax(axis=1)
    for label, teacher_ids, iou in ((2,(0,),.8),(3,(5,6),.45)):
        selected = rows[np.isin(classes,teacher_ids) & (scores.max(axis=1)>conf)]
        boxes = selected[:,:4].copy()
        boxes[:,:2] -= boxes[:,2:]/2
        confidences = selected[:,4:11].max(axis=1)
        for idx in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(),confidences.tolist(),conf,iou)).flatten():
            x,y,bw,bh = boxes[idx]
            box = [(x-left)*w/rw,(y-top)*h/rh,(x+bw-left)*w/rw,(y+bh-top)*h/rh]
            points = np.zeros((17,3))
            if label==2:
                for k,(px,py,point_conf) in enumerate(selected[idx,11:].reshape(15,3)):
                    px,py = (px-left)*w/rw,(py-top)*h/rh
                    if point_conf>.5 and 0<=px<w and 0<=py<h:
                        points[k] = px,py,2
            yield label,box,points,float(confidences[idx])


def road_objects(image, conf=.25):
    """Roadlane, traffic-sign and car teacher detections for one BGR image.

    Returns dicts {cls, box (pixel xyxy), points (17x3 pixels, v in 0/2), score}.
    """
    h, w = image.shape[:2]
    outputs = road_outputs(car_net, image)
    found = [dict(cls=cls, box=box, points=points, score=score)
             for cls, box, points, score in road_markings(outputs, w, h, conf)]
    for car in cars_in_frame(car_net, image, outputs, conf):
        points = np.zeros((17,3))
        for point_idx, point in enumerate(car["points"]):
            if point["drawn"]:
                points[point_idx] = point["x"], point["y"], 2
        found.append(dict(cls=0, box=car["box_xyxy"], points=points, score=float(car["score"])))
    return found


CLASS_NAMES = ("car", "person", "roadlane", "traffic_sign", "truck", "motorcycle")
# COCO detector ids -> dataset class: truck/bus retag a car (keeps its 12 points),
# motorcycle/bicycle are new box-only objects (the car teacher never labels them).
VEHICLE_TYPES = {7: 4, 5: 4, 3: 5, 1: 5}


def detect_vehicles(images, conf=.25, imgsz=640):
    """Plain-detector truck/bus/motorcycle/bicycle boxes: one (xyxy, dataset_class, score) triple per image."""
    results = vehicle_model().predict(images, imgsz=imgsz, conf=conf, classes=sorted(VEHICLE_TYPES),
                               device=tensor_device, verbose=False)
    out = []
    for r in results:
        cls = np.array([VEHICLE_TYPES[int(c)] for c in r.boxes.cls.cpu().numpy()], dtype=int)
        out.append((r.boxes.xyxy.cpu().numpy().reshape(-1,4), cls, r.boxes.conf.cpu().numpy()))
    return out


def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1,4), np.asarray(b, float).reshape(-1,4)
    shared = np.clip(np.minimum(a[:,None,2:], b[None,:,2:]) - np.maximum(a[:,None,:2], b[None,:,:2]), 0, None).prod(2)
    area = lambda x: (x[:,2:]-x[:,:2]).clip(0).prod(1)
    return shared / np.maximum(area(a)[:,None] + area(b)[None,:] - shared, 1e-9)


def vehicle_type_changes(classes, boxes, detections, iou=.5):
    """Decide retags and additions for one frame.

    classes/boxes: existing objects (pixel xyxy). Returns (indices of class-0 cars that
    a truck/bus box matches one-to-one at IoU >= iou, list of (box, score) motorcycle
    boxes overlapping no existing car/truck/motorcycle at IoU >= iou).
    """
    det_boxes, det_cls, det_score = detections
    classes = np.asarray(classes, int)
    boxes = np.asarray(boxes, float).reshape(-1,4)
    trucks = np.flatnonzero(det_cls == 4)
    # Existing trucks take part in the matching so a re-run cannot hand their
    # detection to a neighbouring car; only class-0 winners are retagged.
    cars = np.flatnonzero(np.isin(classes, (0, 4)))
    retag = []
    if len(trucks) and len(cars):
        ious = box_iou(boxes[cars], det_boxes[trucks])
        used_car, used_det = set(), set()
        for flat in np.argsort(-ious, axis=None):
            c, d = np.unravel_index(flat, ious.shape)
            if ious[c, d] < iou:
                break
            if c not in used_car and d not in used_det:
                used_car.add(c); used_det.add(d)
                if classes[cars[c]] == 0:
                    retag.append(int(cars[c]))
    added = []
    vehicles = boxes[np.isin(classes, (0, 4, 5))]
    for d in np.flatnonzero(det_cls == 5):
        others = np.vstack([vehicles, *[b for b,_ in added]]) if added else vehicles
        if len(others) and box_iou(det_boxes[d], others).max() >= iou:
            continue
        added.append((det_boxes[d], float(det_score[d])))
    return sorted(retag), added


def apply_vehicle_types(found, image, conf=.25, imgsz=640):
    """Retag trucks and append motorcycles in a list of teacher dicts (in place)."""
    detections, = detect_vehicles([image], conf, imgsz)
    retag, added = vehicle_type_changes([o["cls"] for o in found], [o["box"] for o in found], detections)
    for i in retag:
        found[i]["cls"] = 4
    found += [dict(cls=5, box=box, points=np.zeros((17,3)), score=score) for box, score in added]
    return found


def infer_image(image, conf=.25, imgsz=640, classes=(0,1,2,3,4,5), *, geometry=True):
    """Teacher detections for a single BGR image (same stages as annotate()).

    geometry=False skips the person stage's 3D height filter (crops / flipped views).
    """
    wanted = set(classes)
    found = []
    if wanted & {0,2,3,4}:
        found += road_objects(image, conf)
    if 1 in wanted:
        det_conf, det_imgsz = person_stage.detector_settings(conf, imgsz)
        found += people([image], det_conf, det_imgsz, geometry=geometry)[0]
    if wanted & {0,4,5}:
        apply_vehicle_types(found, image, conf, imgsz)
    return [obj for obj in found if obj["cls"] in wanted]


def frame_objects(images):
    """Default-setting teacher detections for a batch of BGR images (pipeline path)."""
    persons = people(images)
    vehicles = detect_vehicles(images)
    out = []
    for image, found_people, detections in zip(images, persons, vehicles, strict=True):
        found = road_objects(image) + found_people
        retag, added = vehicle_type_changes([o["cls"] for o in found], [o["box"] for o in found], detections)
        for i in retag:
            found[i]["cls"] = 4
        found += [dict(cls=5, box=box, points=np.zeros((17,3)), score=score) for box, score in added]
        out.append(found)
    return out


def annotate(batch, frames, counts):
    if not batch:
        return
    for (name, image), found in zip(batch, frame_objects([b[1] for b in batch]), strict=True):
        h, w = image.shape[:2]
        labels = []
        for obj in found:
            line = label_line(obj["cls"], obj["box"], obj["points"], w, h)
            if line:
                labels.append(line)
                counts[CLASS_NAMES[obj["cls"]]] += 1
                if obj["cls"] == 1:
                    counts[f"person_{obj.get('source', 'pose')}"] += 1
                    counts["inferred_joints"] += int((obj["points"][:,2] == 1).sum())
        frames[name] = labels
        counts["images"] += 1
        counts["empty_labels"] += not labels


def package(job):
    path, split, dest = job
    marker = dest/"packages"/(path.name+".json")
    if marker.exists():
        report = json.loads(marker.read_text())
        if (report.get("annotation_version") == ANNOTATION_VERSION and report["split"] == split
                and label_store.label_path(dest, split, path.name).is_file()):
            return report
    raw_dir = path.resolve()  # adapter entries are symlinks to the raw package
    index = path/"frames.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines() if line.strip()] if index.exists() else []
    indexed = {r["file"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate index name in {path}")
    names = sorted(set(indexed) | {p.name for p in path.glob("*.jpg")})
    errors, batch, counts, frames = [], [], Counter(), {}
    size = None
    report_frames = os.environ.get("ROAD_FRAME_PROGRESS") == "1"
    for k, name in enumerate(names):
        if report_frames and k % FRAME_PROGRESS_EVERY == 0:
            print("@@progress " + json.dumps({"stage": "build", "package": path.name, "frame": k,
                                              "frames": len(names)}), flush=True)
        if Path(name).name != name:
            raise ValueError(f"Invalid indexed filename in {path}")
        file = path/name
        row = indexed.get(name, {})
        raw = file.read_bytes() if file.is_file() else b""
        if not raw or len(raw) != row.get("jpeg_bytes",len(raw)):
            errors.append([name,"missing, empty or size mismatch"])
            continue
        if row.get("jpeg_sha256") and hashlib.sha256(raw).hexdigest() != row["jpeg_sha256"]:
            errors.append([name,"hash mismatch"])
            continue
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            errors.append([name,"decode failed"])
            continue
        size = size or [image.shape[1], image.shape[0]]
        batch.append((name,image))
        if len(batch) == 4:
            annotate(batch,frames,counts)
            batch.clear()
    annotate(batch,frames,counts)
    label_store.write_labels(label_store.label_path(dest, split, path.name), frames)
    if counts["images"]+len(errors) != len(names):
        raise RuntimeError(f"Unaccounted frames in {path}")
    report = dict(package=path.name,split=split,indexed=len(rows),candidates=len(names),
                  annotation_version=ANNOTATION_VERSION,label_format=label_store.FORMAT,
                  image_dir=label_store.relative_image_dir(dest, raw_dir),
                  image_size=size,
                  person_stage_version=person_stage.VERSION,
                  counts=dict(counts),skipped=errors)
    save_json(marker,report)
    return report


def batch_of(name):
    return name.split("_camera_")[1].removesuffix(".inprogress")


def plan_splits(parts, existing=None):
    """Train/val split by recording batch -> (validation batch, {package: split}).

    Holds out the latest substantial session (10-30% of packages), which leaves the
    recording with the most pedestrian instances for training. Packages already in
    `existing` keep their split, and new packages of a batch seen there follow it,
    so adding packages later never moves a package between splits.
    """
    existing = existing or {}
    names = [Path(p).name for p in parts]
    batches = Counter(batch_of(n) for n in names)
    if len(batches) < 2:
        raise ValueError("Two recording batches required for a disjoint split")
    substantial = [b for b in batches if .1 <= batches[b]/len(names) <= .3]
    val = max(substantial) if substantial else min(batches, key=lambda b: abs(batches[b]/len(names)-.2))
    known = {batch_of(n): s for n, s in existing.items()}
    if "val" in known.values():
        val = next(b for b, s in known.items() if s == "val")
    plan = dict(existing)
    for n in names:
        plan.setdefault(n, known.get(batch_of(n), "val" if batch_of(n) == val else "train"))
    return val, plan


def write_plan(dest, plan):
    plan_file = dest/"split_plan.json"
    if plan_file.exists():
        old = json.loads(plan_file.read_text())
        clash = [n for n in old if n in plan and old[n] != plan[n]]
        if clash:
            raise ValueError(f"Existing split plan differs for {clash[:3]}")
        plan = old | plan
    save_json(plan_file, dict(sorted(plan.items())))
    return plan


def write_summary(dest, val=None):
    """summary.json + data.yaml from every package marker in the dataset."""
    reports = [m for _, _, m in label_store.packages(dest) if m.get("annotation_version")]
    totals = {s:dict(sum((Counter(r["counts"]) for r in reports if r["split"]==s),Counter())) for s in ("train","val")}
    if val is None:
        val = next((batch_of(r["package"]) for r in reports if r["split"] == "val"), None)
    save_json(dest/"summary.json",dict(split_totals=totals,validation_batch=val,packages=len(reports),
              skipped=sum(len(r["skipped"]) for r in reports),car_point_ids=IDS,
              teachers=[str(CAR_MODEL),str(PERSON_MODEL),str(PERSON_DETECTOR),str(COMPLETER),
                        getattr(vehicle_detector,"source_path",str(VEHICLE_DETECTOR))],
              label_format=label_store.FORMAT))
    (dest/"data.yaml").write_text(
        f"path: {dest.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names: {"+", ".join(f"{i}: {n}" for i,n in enumerate(CLASS_NAMES))+"}\nkpt_shape: [17, 3]\n"
        "# packed labels (label_store); expand with the viewer's export before training\n",encoding="utf8")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    dest = args.output.absolute()
    (dest/"packages").mkdir(parents=True,exist_ok=True)
    source = args.source/"camera_staging"
    parts = sorted(p for p in source.iterdir() if p.is_dir())
    plan_file = dest/"split_plan.json"
    val, plan = plan_splits(parts, json.loads(plan_file.read_text()) if plan_file.exists() else None)
    write_plan(dest, plan)
    jobs = [(p, plan[p.name], dest) for p in parts]
    with ProcessPoolExecutor(args.workers, initializer=init_teachers,initargs=(args.threads,args.device)) as pool:
        list(pool.map(package,jobs))
    print(write_summary(dest, val),flush=True)


if __name__ == "__main__":
    main()
