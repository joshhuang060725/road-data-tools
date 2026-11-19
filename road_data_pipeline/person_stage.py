"""Detector-first person stage: plain detector -> crop & zoom -> pose -> plausibility filter.

Why: the old stage ran yolo11n-pose on the full 640 frame and kept only poses a
detector confirmed. On 600 dataset frames that missed 379 of 566 detector people
(mostly scooter riders and anyone under ~150 px). Running pose on the detector
box, cropped and enlarged to 640, recovered 67% of them with yolo11n-pose and 75%
with yolo11m-pose (42% vs 26% for people under 80 px).

Per detected person:
  * pose on the zoomed crop; >= MIN_JOINTS joints with conf >= .5 -> 17 points
    (occluded joints completed by the Completer, v=1), else a box-only row (all v=0);
  * dropped when its ground contact is above the horizon / out of range, or the
    implied height is outside STATURE_M (campaign posters, signs). Boxes cut by the
    bottom image edge skip the height test (their bottom is not the ground contact).
Returns dicts {cls: 1, box, points (17x3 px), score, source} like matched_people().
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import camera_model

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("ROAD_MODEL_DIR", str(ROOT / "models")))
DETECTOR = Path(os.environ.get("ROAD_PERSON_DETECTOR", str(MODEL_DIR / "yolo11n.pt")))
POSE = Path(os.environ.get("ROAD_PERSON_CROP_POSE", str(MODEL_DIR / "yolo11m-pose.pt")))
CALIBRATION = ROOT / "calibration" / "sensing_front.json"
DET_IMGSZ, DET_CONF = 1280, .35
CROP_PAD, CROP_SIZE, POSE_CONF, MATCH_IOU = 1.4, 640, .25, .3
MIN_JOINTS = 6
STATURE_M = (0.9, 2.2)
VERSION = 1


def detector_settings(conf=.25, imgsz=640):
    """Map the pipeline/relabel (conf, imgsz) knobs onto the detector: defaults .25/640 -> .35/1280."""
    return float(np.clip(conf * 1.4, .1, .7)), int(max(640, round(2 * imgsz / 32) * 32))


def box_iou(a, b):
    """a (4,), b (N,4) -> (N,)"""
    b = np.asarray(b, float).reshape(-1, 4)
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter, 1e-6)


class PersonStage:
    def __init__(self, completer, device="cpu", detector=DETECTOR, pose=POSE, calibration=CALIBRATION):
        self.completer = completer
        self.device = device
        self.detector = YOLO(str(detector))
        self.pose = YOLO(str(pose))
        self.calibration = calibration
        self._cams = {}

    def camera(self, w, h):
        if (w, h) not in self._cams:
            self._cams[(w, h)] = camera_model.load(self.calibration, w, h)
        return self._cams[(w, h)]

    def plausible(self, box, w, h):
        if box[3] >= h - 2:  # cut by the bottom edge: no reliable ground contact
            return True, None
        cam = self.camera(w, h)
        g, ok = cam.to_ground([[(box[0] + box[2]) / 2, box[3]]])
        if not ok[0]:
            return False, None
        stature = float(cam.height_above_ground([[(box[0] + box[2]) / 2, box[1]]], g)[0])
        return STATURE_M[0] <= stature <= STATURE_M[1], stature

    def points(self, kp, box, w, h):
        """Pose keypoints (17,3 px, conf) -> label points; same rule as person_points()."""
        xy = kp[:, :2]
        valid = (kp[:, 2] >= .5) & (xy[:, 0] > 0) & (xy[:, 1] > 0) & (xy[:, 0] < w) & (xy[:, 1] < h)
        out = np.zeros((17, 3))
        out[valid, :2] = xy[valid]
        out[valid, 2] = 2
        if 4 <= valid.sum() < 17 and self.completer is not None:
            size = np.maximum(box[2:] - box[:2], 1)
            normalized = np.where(valid[:, None], (xy - box[:2]) / size, 0).astype("float32")
            with torch.inference_mode():
                recon = self.completer(torch.from_numpy(normalized)[None],
                                       torch.from_numpy(valid.astype("float32"))[None])[0].numpy()
            inferred = recon * size + box[:2]
            usable = (~valid & (inferred[:, 0] >= box[0]) & (inferred[:, 0] < box[2])
                      & (inferred[:, 1] >= box[1]) & (inferred[:, 1] < box[3]))
            out[usable, :2] = inferred[usable]
            out[usable, 2] = 1
        return out, int(valid.sum())

    def __call__(self, images, det_conf=DET_CONF, det_imgsz=DET_IMGSZ, geometry=True):
        """images: list of BGR arrays -> list (per image) of person dicts.

        geometry=False skips the 3D plausibility filter: use it for crops/zoomed regions,
        whose pixels do not follow the full-frame camera model.
        """
        dets = self.detector.predict(images, imgsz=det_imgsz, conf=det_conf, classes=[0],
                                     device=self.device, verbose=False)
        crops, owners = [], []
        for i, (image, det) in enumerate(zip(images, dets, strict=True)):
            h, w = image.shape[:2]
            for box, score in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.conf.cpu().numpy()):
                side = max(box[3] - box[1], box[2] - box[0]) * CROP_PAD
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
                if c - a < 4 or d - b < 4:
                    continue
                crop = image[b:d, a:c]
                s = CROP_SIZE / max(crop.shape[:2])
                crops.append(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
                owners.append((i, box, float(score), s, a, b))
        poses = self.pose.predict(crops, imgsz=CROP_SIZE, conf=POSE_CONF, device=self.device,
                                  verbose=False) if crops else []
        found = [[] for _ in images]
        for (i, box, score, s, a, b), r in zip(owners, poses, strict=True):
            h, w = images[i].shape[:2]
            keep, stature = self.plausible(box, w, h) if geometry else (True, None)
            if not keep:
                continue
            best, best_iou = None, MATCH_IOU
            for pb, kp in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
                pb = pb / s + [a, b, a, b]
                iou = box_iou(box, pb[None])[0]
                if iou >= best_iou:
                    k = kp.copy()
                    k[:, :2] = k[:, :2] / s + [a, b]
                    best, best_iou = k, iou
            points, n = self.points(best, box, w, h) if best is not None else (np.zeros((17, 3)), 0)
            if n < MIN_JOINTS:
                points, source = np.zeros((17, 3)), "box_only"
            else:
                source = "crop_pose"
            found[i].append(dict(cls=1, box=box, points=points, score=score, source=source,
                                 stature_m=None if stature is None else round(stature, 3)))
        return found
