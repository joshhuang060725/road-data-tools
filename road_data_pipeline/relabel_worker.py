"""Resident teacher-inference worker for Road Data Studio's "re-run auto label".

Started by road_data_viewer/run_viewer.py as a child process. Protocol is JSON
lines: zero or more {"progress": {"step", "total", "label"}} lines while
loading, then {"ready": true, ...} or {"ready": false, "error": ...}; then one response per request line read from stdin. Never
writes files. Requests:

    {"id": 1, "image": "/abs/path.jpg", "mode": "full" | "region",
     "region": [x1, y1, x2, y2] (normalized, region mode),
     "classes": [0, 1, 2, 3], "attempt": 0, "conf": null | float,
     "flip": null | bool}

attempt 0 reproduces the pipeline teacher settings; higher attempts draw a
seeded variation (confidence, YOLO input size, horizontal-flip TTA and, for
regions, crop margin/offset) so repeated pulls give different candidates.
"""
import inspect
import math
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
# Stray prints (ultralytics, C extensions) must not corrupt the protocol stream.
PROTOCOL = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr


def send(obj):
    PROTOCOL.write(json.dumps(obj) + "\n")
    PROTOCOL.flush()


if not os.environ.get("ROAD_MODEL_DIR") and (HERE / "models").is_dir():
    os.environ["ROAD_MODEL_DIR"] = str(HERE / "models")
if not os.environ.get("ROAD_POSE_PROJECT") and (HERE / "pose_project").is_dir():
    os.environ["ROAD_POSE_PROJECT"] = str(HERE / "pose_project")
sys.path.insert(0, str(HERE))

LOAD_STEPS = ["載入 PyTorch / OpenCV", "車輛關鍵點模型", "補點網路", "人物偵測＋姿態模型",
              "車型偵測模型 (yolo11x)", "預熱推論"]


def progress(step, label=None):
    send({"progress": {"step": step, "total": len(LOAD_STEPS), "label": label or LOAD_STEPS[step - 1]}})


progress(1)
try:
    import cv2
    import numpy as np
    import torch
    import build_vehicle_person_pose as teacher
except Exception as exc:  # missing torch/ultralytics/opencv or model code
    send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
    sys.exit(3)

PERSON_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
CAR_FLIP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13, 14, 15, 16]
CONF_CHOICES = (.1, .15, .2, .3, .35)
IMGSZ_CHOICES = (640, 800, 960)
CAR_ASPECT = 512 / 288


def pick_device(requested):
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def variation(req):
    attempt = max(0, int(req.get("attempt", 0)))
    params = dict(attempt=attempt, conf=.25, imgsz=640, flip=False, margin=.15, shift=[0., 0.])
    if attempt:
        rng = random.Random(f"{req['image']}|{req.get('mode')}|{req.get('region')}|{attempt}")
        params.update(conf=rng.choice(CONF_CHOICES), imgsz=rng.choice(IMGSZ_CHOICES),
                      flip=rng.random() < .5, margin=round(rng.uniform(.05, .35), 3),
                      shift=[round(rng.uniform(-.05, .05), 3), round(rng.uniform(-.05, .05), 3)])
    if req.get("conf") is not None:
        params["conf"] = min(.95, max(.01, float(req["conf"])))
    if req.get("flip") is not None:
        params["flip"] = bool(req["flip"])
    return params


def crop_window(region_px, w, h, params):
    """Region plus margin/offset, grown toward the car net's 16:9 input, inside the image."""
    x1, y1, x2, y2 = region_px
    rw, rh = max(x2 - x1, 1), max(y2 - y1, 1)
    m = params["margin"]
    cx = (x1 + x2) / 2 + params["shift"][0] * rw
    cy = (y1 + y2) / 2 + params["shift"][1] * rh
    cw, ch = max(rw * (1 + 2 * m), 64), max(rh * (1 + 2 * m), 64)
    if cw / ch < CAR_ASPECT:
        cw = ch * CAR_ASPECT
    else:
        ch = cw / CAR_ASPECT
    cw, ch = min(cw, w), min(ch, h)
    left = min(max(cx - cw / 2, 0), w - cw)
    top = min(max(cy - ch / 2, 0), h - ch)
    return [int(left), int(top), int(round(left + cw)), int(round(top + ch))]


def unflip(obj, width):
    box = np.asarray(obj["box"], dtype=float)
    obj["box"] = [width - box[2], box[1], width - box[0], box[3]]
    points = np.asarray(obj["points"], dtype=float).copy()
    drawn = points[:, 2] > 0
    points[drawn, 0] = width - points[drawn, 0]
    order = PERSON_FLIP if obj["cls"] == 1 else CAR_FLIP if obj["cls"] in (0, 4) else list(range(17))
    obj["points"] = points[order]
    return obj


def relabel(req):
    raw = np.fromfile(req["image"], dtype=np.uint8)  # unicode-safe on Windows
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    h, w = image.shape[:2]
    classes = [int(c) for c in req.get("classes") or range(6) if int(c) in range(6)]
    params = variation(req)
    region = None
    crop = [0, 0, w, h]
    if req.get("mode") == "region":
        nx1, ny1, nx2, ny2 = (float(v) for v in req["region"])
        region = [min(nx1, nx2) * w, min(ny1, ny2) * h, max(nx1, nx2) * w, max(ny1, ny2) * h]
        if region[2] - region[0] < 4 or region[3] - region[1] < 4:
            raise ValueError("Region is too small")
        crop = crop_window(region, w, h, params)
    view = image[crop[1]:crop[3], crop[0]:crop[2]]
    if params["flip"]:
        view = cv2.flip(view, 1)
    view = np.ascontiguousarray(view)
    extra = {}
    if "geometry" in inspect.signature(teacher.infer_image).parameters:
        # The person stage's 3D plausibility filter assumes the full, unflipped calibrated frame.
        extra["geometry"] = region is None and not params["flip"]
    found = teacher.infer_image(view, conf=params["conf"], imgsz=params["imgsz"], classes=classes, **extra)
    objects = []
    for obj in found:
        if params["flip"]:
            obj = unflip(obj, view.shape[1])
        box = np.asarray(obj["box"], dtype=float) + [crop[0], crop[1], crop[0], crop[1]]
        points = np.asarray(obj["points"], dtype=float).copy()
        drawn = points[:, 2] > 0
        points[drawn, 0] += crop[0]
        points[drawn, 1] += crop[1]
        if region is not None:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
                continue
        line = teacher.label_line(obj["cls"], box, points, w, h)
        if line:
            objects.append({"line": line, "score": round(float(obj["score"]), 4)})
    params["shift"] = params["shift"] if region is not None else [0., 0.]
    if region is None:
        params.pop("margin")
        params.pop("shift")
    return {"objects": objects, "params": params, "crop": [crop[0] / w, crop[1] / h, crop[2] / w, crop[3] / h],
            "size": [w, h]}


# ---------- car rigid-structure completion ----------
# Car slots per layer (bottom, middle, top): front_1, front_2, rear_1, rear_2.
CAR_LAYERS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))
OFF_IMAGE = 0.5  # corners may land up to half an image outside (viewer PT_MIN/PT_MAX); exports clamp them


def in_reach(xy, w, h):
    return -OFF_IMAGE * w <= xy[0] <= (1 + OFF_IMAGE) * w and -OFF_IMAGE * h <= xy[1] <= (1 + OFF_IMAGE) * h
DIAGONAL = (3, 2, 1, 0)  # opposite corner inside a layer
CALIBRATION = Path(os.environ.get("ROAD_CALIBRATION", str(HERE / "calibration" / "sensing_front.json")))
TEMPLATE_MIN_POINTS = 5     # labelled corners needed before the whole-car template is trusted
TEMPLATE_MIN_LAYERS = 2     # ... spread over at least this many layers (else height is unknown)
TEMPLATE_MAX_REL = 0.08     # accept the template when mean residual <= 8 % of the box height
TEMPLATE_MAX_PX = 6.0       # ... or <= 6 px (small, far cars)
_camera_cache = {}
_template_cache = {}


def camera_for(w, h, pitch_deg=0.0):
    """Ground-plane camera model scaled to (w, h) and tilted by the frame's pitch
    correction (add_world_positions / frame_pitch), or None when unavailable."""
    try:
        key = (w, h, CALIBRATION.stat().st_mtime)
    except OSError:
        return None
    if key not in _camera_cache:
        try:
            import camera_model  # read-only use of the calibration module
            _camera_cache[key] = camera_model.load(CALIBRATION, w, h)
        except Exception as exc:
            print(f"camera model unavailable: {exc}", file=sys.stderr)
            _camera_cache[key] = None
    cam = _camera_cache[key]
    return cam.with_pitch_offset(pitch_deg) if cam is not None and pitch_deg else cam


def car_template():
    """(rigid module, learned 12-point template params) or (None, None)."""
    try:
        import car_rigid
        path = car_rigid.TEMPLATE_PATH
        key = path.stat().st_mtime
        if _template_cache.get("key") != key:
            _template_cache.update(key=key, params=car_rigid.load_template(path))
        return car_rigid, _template_cache["params"]
    except Exception as exc:
        print(f"car template unavailable: {exc}", file=sys.stderr)
        return None, None


def _geometry_fill(cam, px, known, w, h, filled):
    """Stage 1: complete a 3-of-4 layer from the camera geometry (in place).

    Bottom face: lift visible corners onto the plane at the calibrated car-bottom
    height, complete the rectangle there (missing = a + c - diagonal), reproject.
    Middle/top faces: estimate the layer height from corners whose bottom is known
    (height on the vertical through the ground point), then project the missing
    corners straight up. Without calibration, or outside its valid range, falls back
    to an image-space parallelogram (also used for a 3-of-4 top face, where it was
    more accurate on 300 dataset cars: ~8 px vs ~12 px median; bottom ~10 vs ~16).
    """
    def put(slot, xy, method):
        if in_reach(xy, w, h):
            px[slot], known[slot] = xy, True
            filled[slot] = method

    ground = {}
    if cam is not None:
        base = cam.car_bottom_height_m
        xz, ok = cam.to_ground(px[:4], base)
        ground = {i: xz[i] for i in range(4) if known[i] and ok[i]}
        if len(ground) == 3:
            m = next(i for i in range(4) if i not in ground)
            a, c = (i for i in range(4) if i not in (m, DIAGONAL[m]))
            g = ground[a] + ground[c] - ground[DIAGONAL[m]]
            proj, front = cam.project([[g[0], base, g[1]]])
            if front[0]:
                put(m, proj[0], "ground_plane")
                ground[m] = g
        for layer in CAR_LAYERS[1:]:
            if layer is CAR_LAYERS[2] and sum(known[s] for s in layer) == 3:
                continue  # top face: in-layer parallelogram measured more accurate
            heights = [float(cam.height_above_ground(px[layer[i]], ground[i])[0])
                       for i in range(4) if known[layer[i]] and i in ground]
            if not heights:
                continue
            height = float(np.median(heights))
            for i in range(4):
                if not known[layer[i]] and i in ground:
                    proj, front = cam.project([[ground[i][0], height, ground[i][1]]])
                    if front[0]:
                        put(layer[i], proj[0], "vertical_height")
    for layer in CAR_LAYERS:  # image-space fallback for anything still 3-of-4
        have = [i for i in range(4) if known[layer[i]]]
        if len(have) == 3:
            m = next(i for i in range(4) if i not in have)
            a, c = (i for i in range(4) if i not in (m, DIAGONAL[m]))
            put(layer[m], px[layer[a]] + px[layer[c]] - px[layer[DIAGONAL[m]]], "parallelogram")


def _template_fit(w, h, cars, min_points=TEMPLATE_MIN_POINTS):
    """Stage 2: fit the learned rigid template (car_rigid.fit: x, z, yaw, scale on the road)
    to every eligible car at once. cars: [{"px" (12,2), "vis" (12,) bool, "box" xyxy px,
    "pitch"}]. Returns one dict or None per car: proj (12,2), front, residual, rel, ok, pose."""
    rigid, params = car_template()
    cam = camera_for(w, h)
    out = [None] * len(cars)
    if rigid is None or cam is None:
        return out
    idx = [i for i, c in enumerate(cars)
           if c["vis"].sum() >= min_points and
           sum(c["vis"][list(layer)].any() for layer in CAR_LAYERS) >= TEMPLATE_MIN_LAYERS]
    if not idx:
        return out
    kps = np.stack([cars[i]["px"] for i in idx])
    vis = np.stack([cars[i]["vis"] for i in idx])
    boxes = np.array([cars[i]["box"] for i in idx], float)
    pitches = [float(cars[i].get("pitch") or 0.0) for i in idx]
    pose, _, res, world = rigid.fit(cam, params, kps, vis, boxes, iters=300, pitch_offsets_deg=pitches)
    for j, i in enumerate(idx):
        cam_i = cam.with_pitch_offset(pitches[j]) if pitches[j] else cam
        proj, front = cam_i.project(world[j])
        box_h = max(8.0, boxes[j][3] - boxes[j][1])
        r = float(res[j])
        out[i] = {"proj": proj, "front": front, "residual_px": round(r, 2), "rel": round(r / box_h, 4),
                  "ok": bool(r / box_h <= TEMPLATE_MAX_REL or r <= TEMPLATE_MAX_PX),
                  "pose": {"x_m": round(float(pose[j, 0]), 2), "z_m": round(float(pose[j, 1]), 2),
                           "yaw_deg": round(math.degrees(float(pose[j, 2])), 1),
                           "scale": round(float(np.exp(pose[j, 3])), 3)}}
    return out


def _car_input(item, w, h):
    pts = np.asarray(item["points"], dtype=float).reshape(17, 3).copy()
    px = pts[:, :2] * [w, h]
    known = pts[:, 2] > 0
    box = item.get("box")
    if box and len(box) == 4:
        cx, cy, bw, bh = (float(v) for v in box)
        xyxy = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
    elif known[:12].any():
        k = px[:12][known[:12]]
        xyxy = [k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()]
    else:
        xyxy = [0, 0, 1, 1]
    return pts, px, known, xyxy


def complete_car(req):
    """Fill hidden cuboid corners of one or many cars from their visible ones.

    Stage 1 (_geometry_fill) completes any layer with 3 of 4 corners. Stage 2 fits the
    learned rigid template (calibration/car_template.json) to cars of class 0 with at least
    5 labelled corners on 2+ layers; when the fit is good (TEMPLATE_MAX_REL / TEMPLATE_MAX_PX)
    every missing corner comes from its projection (more accurate than stage 1), otherwise
    stage 1's result stands. Trucks (class 4) only get
    stage 1: the car template does not fit them. New corners get visibility 1 (occluded).

    Request: {"size": [w, h], "points": 17x3 normalised, "box": [cx, cy, bw, bh], "cls",
              "pitch_deg"}  or  {"size", "items": [{...same keys...}], "template": bool}
    """
    w, h = (int(v) for v in req["size"])
    single = "items" not in req
    items = [req] if single else req["items"]
    use_template = req.get("template", True)
    state = []
    for item in items:
        pts, px, known, xyxy = _car_input(item, w, h)
        orig = known.copy()
        filled = {}
        cam = camera_for(w, h, float(item.get("pitch_deg") or 0.0))
        _geometry_fill(cam, px, known, w, h, filled)
        state.append(dict(pts=pts, px=px, known=known, orig=orig, filled=filled, box=xyxy,
                          cls=int(item.get("cls", 0)), pitch=float(item.get("pitch_deg") or 0.0)))
    fits = [None] * len(state)
    want = [i for i, s in enumerate(state) if use_template and s["cls"] == 0 and not s["orig"][:12].all()]
    if want:
        got = _template_fit(w, h, [{"px": state[i]["px"][:12], "vis": state[i]["orig"][:12],
                                    "box": state[i]["box"], "pitch": state[i]["pitch"]} for i in want])
        for i, f in zip(want, got):
            fits[i] = f
    results = []
    for s, fit in zip(state, fits):
        px, known, filled = s["px"], s["known"], s["filled"]
        if fit and fit["ok"]:  # a good template fit beats the per-layer geometry (measured on
            for slot in range(12):  # 150 dataset cars: median 10-12 % of box height vs 12-16 %, p90 18-20 % vs 26-28 %)
                xy = fit["proj"][slot]
                if not s["orig"][slot] and fit["front"][slot] and in_reach(xy, w, h):
                    px[slot], known[slot] = xy, True
                    filled[slot] = "template"
        pts = s["pts"]
        for slot in filled:
            pts[slot] = [px[slot][0] / w, px[slot][1] / h, 1]
        result = {"points": pts.tolist(), "filled": {str(k): v for k, v in filled.items()}}
        if fit:
            result["template"] = {k: fit[k] for k in ("residual_px", "rel", "ok", "pose")}
        results.append(result)
    calibrated = camera_for(w, h) is not None
    if single:
        return {**results[0], "calibrated": calibrated}
    return {"items": results, "calibrated": calibrated}


def fit_car(req):
    """Fit the rigid template to one car and return its 12 projected corners (normalised)
    for the viewer's ghost overlay, whether or not the fit is good enough to fill points."""
    w, h = (int(v) for v in req["size"])
    pts, px, known, xyxy = _car_input(req, w, h)
    fit = _template_fit(w, h, [{"px": px[:12], "vis": known[:12], "box": xyxy,
                                "pitch": float(req.get("pitch_deg") or 0.0)}], min_points=4)[0]
    if fit is None:
        return {"fit": None, "reason": "need 4+ labelled corners on 2+ layers, calibration and template"}
    corners = [[float(x) / w, float(y) / h, bool(f)] for (x, y), f in zip(fit["proj"], fit["front"])]
    return {"fit": {"corners": corners, **{k: fit[k] for k in ("residual_px", "rel", "ok", "pose")}}}


# ---------- structure transfer along a track ----------
def _car_shape(cam, px, vis, box, rigid, params):
    """3D corners (12,3) in the car frame (x right, y up, z forward, metres) of one carefully
    labelled car: fit the template pose, then move each labelled corner onto its pixel ray
    (closest point to the template corner), so the shape reprojects exactly onto the labels."""
    pose, _, res, world = rigid.fit(cam, params, px[None], vis[None], np.asarray([box], float), iters=400)
    pose, world = pose[0], world[0].copy()
    rays = cam.rays(px)  # level frame: x right, y down, z forward
    origin = np.array([0.0, cam.height_m, 0.0])
    for k in range(12):
        if not vis[k]:
            continue
        d = np.array([rays[k, 0], -rays[k, 1], rays[k, 2]])
        d /= np.linalg.norm(d)
        t = max(0.5, float((world[k] - origin) @ d))
        world[k] = origin + t * d
    # world -> car frame (undo translation and yaw; scale stays in the shape)
    yaw = pose[2]
    dx, dz = world[:, 0] - pose[0], world[:, 2] - pose[1]
    shape = np.c_[dx * math.cos(yaw) - dz * math.sin(yaw), world[:, 1], dx * math.sin(yaw) + dz * math.cos(yaw)]
    return shape, pose, float(res[0])


def _fit_shape(cam, shape, kps, vis, boxes, pitches, init_yaw=None, iters=300, kp_weight=0.5):
    """Pose (x, z, yaw, small scale) of a fixed 3D shape in many frames: projected corner box
    matches the labelled box, plus a weaker pull towards the frame's own (teacher) corners."""
    rigid, _ = car_template()
    cp = cam.torch_params()
    cache = {}
    for d in pitches:
        if d not in cache:
            cache[d] = cam.with_pitch_offset(d).R
    cp["R"] = torch.tensor(np.stack([cache[d] for d in pitches]))
    T = torch.tensor(shape, dtype=torch.float64)
    init = rigid.initial_pose(cam, kps, vis, boxes)
    best = None
    yaws = [None] + ([init_yaw] if init_yaw is not None else [])
    for y0 in yaws:
        p0 = init.copy()
        if y0 is not None:
            p0[:, 2] = y0
        pose = torch.tensor(p0, requires_grad=True)
        K, V, B = torch.tensor(kps), torch.tensor(vis, dtype=torch.float64), torch.tensor(boxes)
        size = (B[:, 3] - B[:, 1]).clamp(min=8)[:, None]
        opt = torch.optim.Adam([pose], lr=0.05)
        for _ in range(iters):
            opt.zero_grad()
            P = rigid.project(cp, rigid.place(T, pose))
            box = torch.stack([P[..., 0].min(1).values, P[..., 1].min(1).values,
                               P[..., 0].max(1).values, P[..., 1].max(1).values], -1)
            box_loss = rigid.huber((box - B) / size, 0.05).mean(1)
            r = (P - K).norm(dim=-1) / size
            kp_loss = (rigid.huber(r, 0.05) * V).sum(1) / V.sum(1).clamp(min=1)
            loss = (box_loss + kp_weight * kp_loss + 0.5 * (pose[:, 3] / 0.05) ** 2 * 1e-3)
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            P = rigid.project(cp, rigid.place(T, pose))
            box = torch.stack([P[..., 0].min(1).values, P[..., 1].min(1).values,
                               P[..., 0].max(1).values, P[..., 1].max(1).values], -1)
            err = ((box - B).abs().mean(1) / size[:, 0]).numpy()
        cand = (pose.detach().numpy(), P.numpy(), err)
        if best is None:
            best = cand
        else:
            better = cand[2] < best[2]
            best = (np.where(better[:, None], cand[0], best[0]), np.where(better[:, None, None], cand[1], best[1]),
                    np.minimum(cand[2], best[2]))
    return best


def transfer_car(req):
    """Carry one carefully labelled car's 3D structure to the same car in other frames.

    The source car gives a per-car 3D shape (_car_shape). In each target frame only the pose
    is fitted (x, z, yaw; scale held near 1) to that frame's box and, weakly, its own corners,
    with the frame's pitch correction, so depth/perspective follow the camera model while the
    proportions stay those of the accurate label. Returns new 12 corners per target:
    visibility = the target's own when it had the corner, else 1 (occluded); 0 when more
    than half an image outside (corners just off-image are kept, exports clamp them).

    {"size", "source": {"points", "box", "pitch_deg"}, "targets": [{"points", "box", "pitch_deg"}]}
    """
    w, h = (int(v) for v in req["size"])
    rigid, params = car_template()
    if rigid is None or camera_for(w, h) is None:
        raise RuntimeError("Needs camera calibration and car template")
    src = req["source"]
    _, spx, sknown, sbox = _car_input(src, w, h)
    if sknown[:12].sum() < 4:
        raise ValueError("Source car needs at least 4 labelled corners")
    scam = camera_for(w, h, float(src.get("pitch_deg") or 0.0))
    shape, spose, sres = _car_shape(scam, spx[:12], sknown[:12], sbox, rigid, params)
    targets = req.get("targets") or []
    if not targets:
        return {"items": [], "source_residual_px": round(sres, 2)}
    data = [_car_input(t, w, h) for t in targets]
    kps = np.stack([d[1][:12] for d in data])
    vis = np.stack([d[2][:12] for d in data])
    boxes = np.array([d[3] for d in data], float)
    pitches = [round(float(t.get("pitch_deg") or 0.0), 4) for t in targets]
    pose, proj, err = _fit_shape(camera_for(w, h), shape, kps, vis, boxes, pitches, init_yaw=float(spose[2]))
    items = []
    for i, (pts, _, known, _) in enumerate(data):
        out = pts.copy()
        for k in range(12):
            x, y = proj[i, k]
            if in_reach((x, y), w, h):
                out[k] = [x / w, y / h, int(pts[k, 2]) if known[k] else 1]
            else:
                out[k] = [0, 0, 0]
        items.append({"points": out.tolist(), "box_err": round(float(err[i]), 4),
                      "pose": {"x_m": round(float(pose[i, 0]), 2), "z_m": round(float(pose[i, 1]), 2),
                               "yaw_deg": round(math.degrees(float(pose[i, 2])), 1)}})
    return {"items": items, "source_residual_px": round(sres, 2)}


def follow_car(req):
    """Predict only the manually corrected slots, over at most five consecutive frames."""
    source, targets, slots = req["source"], req["targets"], req["slots"]
    prev = cv2.imread(source["image"], cv2.IMREAD_GRAYSCALE)
    items = [{} for _ in targets]
    if prev is None:
        return {"items": items}
    h, w = prev.shape
    dims = np.array([w, h])
    visible = [k for k in slots if source["points"][k][2] == 2 and
               all(0 <= p < 1 for p in source["points"][k][:2])]
    xy = np.array([source["points"][k][:2] for k in visible], np.float32).reshape(-1, 2) * dims
    lk = {"winSize": (15, 15), "maxLevel": 2}
    for target, changes in zip(targets, items):
        if not visible:
            break
        gray = cv2.imread(target["image"], cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != prev.shape:
            break
        xy = xy.astype(np.float32)
        nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, xy, None, **lk)
        good = [i for i, k in enumerate(visible) if ok[i, 0] and err[i, 0] < 22 and
                target["points"][k][2] != 1 and np.isfinite(nxt[i]).all()]
        if not good:
            break
        back, found, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt[good], None, **lk)
        cx, cy, bw, bh = target["box"]
        keep = []
        for i, p, valid in zip(good, back, found):
            x, y = nxt[i] / dims
            if (valid[0] and np.linalg.norm(p - xy[i]) <= 1.5 and
                    0 <= x <= 1 and 0 <= y <= 1 and
                    abs(x - cx) <= .65 * bw and abs(y - cy) <= .65 * bh):
                k = visible[i]
                old = target["points"][k]
                if old[2] != 2 or np.linalg.norm(nxt[i] - np.asarray(old[:2]) * dims) >= 1:
                    changes[k] = [float(x), float(y), 2]
                keep.append(i)
        prev, xy, visible = gray, nxt[keep], [visible[i] for i in keep]

    # An occluded point can only be proposed if several manual corners support the 3D fit.
    anchors = {k for k in slots if source["points"][k][2]}
    occluded = [(i, target) for i, target in enumerate(targets)
                if not target["edited"] and any(target["points"][k][2] == 1 for k in anchors)]
    if (occluded and len(anchors) >= 4 and len({k // 4 for k in anchors}) >= 2 and
            camera_for(w, h) is not None and car_template()[0] is not None):
        manual = {**source, "points": [p if k in anchors else [0, 0, 0]
                                      for k, p in enumerate(source["points"])]}
        fit = transfer_car({"size": [w, h], "source": manual, "targets": [t for _, t in occluded]})
        if fit["source_residual_px"] <= max(3, .08 * h * source["box"][3]):
            for (i, target), projected in zip(occluded, fit["items"]):
                if projected["box_err"] <= .10:
                    for k in anchors:
                        old, new = target["points"][k], projected["points"][k]
                        if (old[2] == 1 and new[2] and
                                np.linalg.norm((np.asarray(new[:2]) - old[:2]) * dims) >= 1):
                            items[i][k] = new
    return {"items": items}


def load_teachers(threads, device):
    """teacher.init_teachers split into steps so the viewer can show progress. Falls back to
    the single call if init_teachers has changed shape since this was written."""
    src = inspect.getsource(teacher.init_teachers)
    expected = ("readNetFromONNX(str(CAR_MODEL))", "Completer()", "person_stage.PersonStage(", "vehicle_model()")
    if not all(e in src for e in expected) or src.count("\n") > 11:
        progress(2, "載入全部模型")
        teacher.init_teachers(threads, device)
        return
    teacher.tensor_device = device
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    progress(2)
    teacher.car_net = cv2.dnn.readNetFromONNX(str(teacher.CAR_MODEL))
    progress(3)
    completer = teacher.Completer().cpu().eval()
    completer.load_state_dict(torch.load(teacher.COMPLETER, weights_only=True, map_location="cpu"))
    teacher.completer = completer
    progress(4)
    teacher.people = teacher.person_stage.PersonStage(completer, device, detector=teacher.PERSON_DETECTOR,
                                                      pose=teacher.PERSON_MODEL)
    progress(5)
    teacher.vehicle_model()


def main():
    device = pick_device(os.environ.get("ROAD_RELABEL_DEVICE", "auto"))
    threads = int(os.environ.get("ROAD_RELABEL_THREADS", "4"))
    try:
        load_teachers(threads, device)
        progress(6)
        warm = np.zeros((288, 512, 3), np.uint8)
        teacher.infer_image(warm)
    except Exception as exc:
        send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(4)
    send({"ready": True, "device": device, "python": sys.executable,
          "models": [str(teacher.CAR_MODEL), str(teacher.PERSON_MODEL),
                     str(teacher.PERSON_DETECTOR), str(teacher.COMPLETER)]})
    for line in sys.stdin:
        if not line.strip():
            continue
        req = {}
        try:
            req = json.loads(line)
            started = time.perf_counter()
            op = req.get("op")
            handler = {"complete_car": complete_car, "fit_car": fit_car, "transfer_car": transfer_car,
                       "follow_car": follow_car}.get(op, relabel)
            if op == "track_lane":
                from lane_track import track_lane
                result = track_lane(req, teacher.infer_image)
            else:
                result = handler(req)
            result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
            send({"id": req.get("id"), **result})
        except Exception as exc:
            send({"id": req.get("id"), "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
