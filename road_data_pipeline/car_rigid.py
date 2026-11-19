"""Rigid 12-keypoint car template: learn it from labels, then fit each car's 3D pose.

The car keypoint teacher gives 12 cuboid-like points (bottom/middle/top x
front/rear x right(_1)/left(_2)). Individually they are noisy and the 'bottom'
layer is not on the road, so projecting points to the ground one by one gives
unstable sizes. Instead one shared, left/right-symmetric 3D template is learned
(car frame: x right, y up, z forward, origin on the road under the car centre),
and every car is fitted as template * scale at (x, z, yaw) on the road,
minimising robust reprojection error plus a box-bottom ground-contact term.

    python car_rigid.py learn <pose_dataset> [--cars 20000]   # writes calibration/car_template.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

import camera_model
import label_store

ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT / "calibration" / "car_template.json"
DEFAULT_CALIBRATION = ROOT / "calibration" / "sensing_front.json"
# slot -> (side: +1 right/_1, -1 left/_2), layer index (0 bottom, 1 middle, 2 top), end (+1 front, -1 rear)
SLOTS = [(+1, 0, +1), (-1, 0, +1), (+1, 0, -1), (-1, 0, -1),
         (+1, 1, +1), (-1, 1, +1), (+1, 1, -1), (-1, 1, -1),
         (+1, 2, +1), (-1, 2, +1), (+1, 2, -1), (-1, 2, -1)]
SIDE = torch.tensor([s for s, _, _ in SLOTS], dtype=torch.float64)
LAYER = [l for _, l, _ in SLOTS]
END = [e for _, _, e in SLOTS]
HALF_WIDTH = 0.9  # gauge: bottom layer is 1.8 m wide


def build_template(p):
    """p: (3 layers, 4) -> half_width, height, front_z, rear_z per layer -> (12, 3)."""
    rows = []
    for side, layer, end in SLOTS:
        hw = p.new_tensor(HALF_WIDTH) if layer == 0 else p[layer, 0]
        z = p[layer, 2] if end > 0 else p[layer, 3]
        rows.append(torch.stack([side * hw, p[layer, 1], z]))
    return torch.stack(rows)


def default_params():
    return torch.tensor([[HALF_WIDTH, 0.25, 2.2, -2.2], [0.88, 0.75, 2.1, -2.1], [0.65, 1.45, 0.9, -1.4]],
                        dtype=torch.float64)


def project(cp, world):
    """world (..., 3) [x, y up, z] -> pixels (..., 2), differentiable."""
    level = torch.stack([world[..., 0], cp["h"] - world[..., 1], world[..., 2]], -1)
    R = torch.as_tensor(cp["R"])
    cam = level @ R.T if R.dim() == 2 else torch.einsum("nij,nkj->nki", R, level)  # per-car rotation
    z = cam[..., 2:].clamp(min=0.3)
    u = cam[..., :2] / z
    scale = 2 / (1 + torch.sqrt((1 - 4 * cp["k"] * (u ** 2).sum(-1, keepdim=True)).clamp(min=1e-9)))
    return u * scale * cp["f"] + torch.tensor(cp["c"], dtype=u.dtype)


def place(template, pose):
    """template (12,3), pose (N,4) [x, z, yaw, log_scale] -> world points (N,12,3)."""
    yaw, s = pose[:, 2:3], torch.exp(pose[:, 3:4])
    tx, ty, tz = (template[None, :, i] * s for i in range(3))
    wx = pose[:, :1] + tx * torch.cos(yaw) + tz * torch.sin(yaw)
    wz = pose[:, 1:2] - tx * torch.sin(yaw) + tz * torch.cos(yaw)
    return torch.stack([wx, ty, wz], -1)


def huber(r, delta):
    a = r.abs()
    return torch.where(a < delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))


def initial_pose(cam, kps, vis, boxes):
    """Rough pose from the ground projection of the box bottom and the bottom-point axis."""
    n = len(kps)
    foot = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    g, ok = cam.to_ground(foot)
    g[~ok] = [0.0, 20.0]
    pose = np.zeros((n, 4))
    pose[:, 0] = g[:, 0]
    pose[:, 1] = g[:, 1] + 2.0
    front = kps[:, [0, 1], :].mean(1)
    rear = kps[:, [2, 3], :].mean(1)
    gf, okf = cam.to_ground(front, 0.25)
    gr, okr = cam.to_ground(rear, 0.25)
    d = gf - gr
    good = okf & okr & (np.linalg.norm(d, axis=1) > 0.3)
    pose[good, 2] = np.arctan2(d[good, 0], d[good, 1])
    # facing the camera when the front pair is lower in the image than the rear pair
    fallback = np.where(front[:, 1] > rear[:, 1], math.pi, 0.0)
    pose[~good, 2] = fallback[~good]
    return pose


def fit(cam, template_params, kps, vis, boxes, iters=300, learn_template=False, scale_sigma=0.12,
        pitch_offsets_deg=None):
    """Fit poses for N cars at once. kps (N,12,2) px, vis (N,12) bool, boxes (N,4) xyxy px."""
    cp = cam.torch_params()
    if pitch_offsets_deg is not None:  # per-car camera pitch (per-frame correction)
        cache = {}
        for d in np.round(np.asarray(pitch_offsets_deg, float), 4):
            if d not in cache:
                cache[d] = cam.with_pitch_offset(d).R
        cp["R"] = torch.tensor(np.stack([cache[d] for d in np.round(np.asarray(pitch_offsets_deg, float), 4)]))
    pose = torch.tensor(initial_pose(cam, kps, vis, boxes), requires_grad=True)
    tp = template_params.clone().requires_grad_(learn_template)
    K = torch.tensor(kps)
    V = torch.tensor(vis, dtype=torch.float64)
    B = torch.tensor(boxes)
    size = (B[:, 3] - B[:, 1]).clamp(min=8)[:, None]
    groups = [{"params": [pose], "lr": 0.05}] + ([{"params": [tp], "lr": 0.01}] if learn_template else [])
    opt = torch.optim.Adam(groups)
    for i in range(iters):
        opt.zero_grad()
        T = build_template(tp)
        W = place(T, pose)
        P = project(cp, W)
        r = ((P - K).norm(dim=-1) / size)  # residual relative to box height
        kp_loss = (huber(r, 0.05) * V).sum(1) / V.sum(1).clamp(min=1)
        # tyres touch the road: lowest projected ground corner ~ box bottom
        ground = W[:, :4].clone()
        ground = torch.stack([ground[..., 0], torch.zeros_like(ground[..., 1]), ground[..., 2]], -1)
        Pg = project(cp, ground)
        bottom = huber((Pg[..., 1].max(1).values - B[:, 3]) / size[:, 0], 0.05)
        prior = 0.5 * (pose[:, 3] / scale_sigma) ** 2 * 1e-3
        loss = (kp_loss + 0.5 * bottom + prior).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        T = build_template(tp)
        W = place(T, pose)
        P = project(cp, W)
        r = ((P - K).norm(dim=-1) * V).sum(1) / V.sum(1).clamp(min=1)
    return pose.detach().numpy(), tp.detach(), r.numpy(), W.numpy()


def load_template(path=TEMPLATE_PATH):
    spec = json.loads(Path(path).read_text())
    return torch.tensor(spec["layers"], dtype=torch.float64)


def learn(dataset: Path, n_cars: int, calibration: Path):
    frames = [rows for name, split, _ in label_store.packages(dataset)
              for rows in label_store.read_labels(label_store.label_path(dataset, split, name)).values()]
    random.Random(0).shuffle(frames)
    kps, vis, boxes = [], [], []
    for rows in frames:
        for line in rows:
            v = np.array(line.split(), float)
            if int(v[0]) != 0:
                continue
            p = v[5:].reshape(17, 3)[:12]
            if not (p[:, 2] > 0).all():
                continue
            cx, cy, bw, bh = v[1:5]
            kps.append(p[:, :2] * [1920, 1080])
            vis.append(p[:, 2] > 0)
            boxes.append([(cx - bw / 2) * 1920, (cy - bh / 2) * 1080, (cx + bw / 2) * 1920, (cy + bh / 2) * 1080])
        if len(kps) >= n_cars:
            break
    kps, vis, boxes = np.array(kps), np.array(vis), np.array(boxes)
    keep = (boxes[:, 3] - boxes[:, 1]) > 40  # learn the shape from cars big enough to resolve it
    kps, vis, boxes = kps[keep], vis[keep], boxes[keep]
    cam = camera_model.load(calibration, 1920, 1080)
    print(f"learning from {len(kps)} cars")
    pose, tp, res, _ = fit(cam, default_params(), kps, vis, boxes, iters=1500, learn_template=True)
    layers = tp.numpy().round(4).tolist()
    layers[0][0] = HALF_WIDTH
    s = np.exp(pose[:, 3])
    report = {"layers": layers,
              "layer_fields": ["half_width_m", "height_m", "front_z_m", "rear_z_m"],
              "notes": "rows: bottom, middle, top keypoint layers; bottom half-width fixed at 0.9 m (gauge)",
              "learned_from_cars": int(len(kps)),
              "fit_residual_px_p50_p90": [round(float(x), 2) for x in np.percentile(res, [50, 90])],
              "scale_p10_p50_p90": [round(float(x), 3) for x in np.percentile(s, [10, 50, 90])]}
    TEMPLATE_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("learn")
    p.add_argument("dataset", type=Path)
    p.add_argument("--cars", type=int, default=20000)
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    args = parser.parse_args()
    learn(args.dataset, args.cars, args.calibration)
