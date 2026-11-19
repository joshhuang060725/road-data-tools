"""Track one lane line through a package, starting from a single annotated frame.

Each step:
  1. predict: move the curve by the *normal* component of optical flow near it. Road texture
     and dashes slide along a lane line, so the along-line component would drag the curve down
     and out of the image; a lane itself only moves sideways in the image.
  2. correct: snap to a lane-teacher detection (low confidence) that matches the prediction,
     keeping the annotator's lateral bias against the model measured on the seed frame;
     otherwise slide it sideways so the image profile across the line matches the previous
     frame (keeps whatever convention the annotator used: paint edge, double-line gap, curb).
  3. stop when the line is lost, leaves the image, runs into another labelled lane, or has
     been carried by flow alone for too many frames (drift).

The curve keeps the seed's extent, point count, slot order and arc spacing, so output rows
look like the annotation the user drew.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "road_data_viewer"))
from lane_geometry import lane_distance, lane_profile, x_at

GRID = np.linspace(0, 1, 61)
MODEL_CONF = .10          # lane teacher threshold used for snapping (pipeline uses .25)
FLOW_ONLY_LIMIT = 5       # consecutive frames without a model or image correction before stopping
MAX_BIAS = .055           # larger seed offsets against the model mean the detection is another line
PROFILE_SHIFT = 4.0       # px (960-wide working image) the appearance refinement may move a point
GRAY_WIDTH = 960


def load_gray(path):
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("無法讀取車道線影格")
    h, w = image.shape[:2]
    width = min(GRAY_WIDTH, w)
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (width, round(h * width / w)))
    return image, gray


def polyline(points):
    """(xy, arc fractions) of the visible slots in slot order, or None if too short."""
    xy = np.asarray([(x, y) for x, y, v in points[:15] if v], dtype=float)
    if len(xy) < 2:
        return None
    steps = np.linalg.norm(np.diff(xy * [16, 9], axis=0), axis=1)
    keep = np.r_[True, steps > 1e-5]
    arc = np.r_[0, np.cumsum(steps)][keep]
    if len(arc) < 2 or arc[-1] < .14:
        return None
    return xy[keep], arc / arc[-1]


def sample(curve, fractions):
    xy, t = curve
    return np.stack([np.interp(fractions, t, c) for c in xy.T], axis=-1)


def dense(points):
    curve = polyline(points)
    return None if curve is None else sample(curve, GRID)


def _normals(px):
    """Unit normals of a smooth cubic fit. Per-point differences would follow small zigzags in
    the annotation, and shifting along those normals amplifies the zigzag frame after frame."""
    t = np.linspace(0, 1, len(px))
    tangent = np.stack([np.polyval(np.polyder(np.polyfit(t, c, 3)), t) for c in px.T], axis=1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)


def _profile(xy):
    return lane_profile([[x, y, 2] for x, y in xy if 0 <= x <= 1 and 0 <= y <= 1])


def _inside(xy, margin=0.0):
    return np.all((xy >= -margin) & (xy <= 1 + margin), axis=1)


# ---------- 1. prediction ----------
def normal_flow(prev, gray, xy):
    """Shift the dense curve along its normals by the local median normal flow, or None."""
    if prev.shape != gray.shape:
        return None
    dims = np.array(prev.shape[::-1], dtype=float)
    px = xy * dims
    mask = np.zeros_like(prev)
    cv2.polylines(mask, [px.astype(np.int32)], False, 255, 19)
    starts = cv2.goodFeaturesToTrack(prev, 70, .012, 5, mask=mask)
    if starts is None:
        return None
    moved, status, error = cv2.calcOpticalFlowPyrLK(prev, gray, starts, None)
    good = status.ravel().astype(bool) & (error.ravel() < 23) & np.isfinite(moved).all(axis=(1, 2))
    if good.sum() < 5:
        return None
    starts, moved = starts[good], moved[good]
    back, status, _ = cv2.calcOpticalFlowPyrLK(gray, prev, moved, None)
    good = status.ravel().astype(bool) & (np.linalg.norm((back - starts)[:, 0], axis=1) < 1.7)
    if good.sum() < 5:
        return None
    at, delta = starts[good, 0], (moved - starts)[good, 0]
    normal = _normals(px)
    distance = np.linalg.norm(at[:, None] - px, axis=2)
    nearest, local = np.argmin(distance, axis=1), np.min(distance, axis=1) <= 12
    if local.sum() < 5:
        return None
    along = np.sum(delta[local] * normal[nearest[local]], axis=1)
    positions = GRID[nearest[local]]
    bins = np.minimum((positions * 5).astype(int), 4)
    anchors = [(float(np.median(positions[bins == k])), float(np.median(along[bins == k])))
               for k in range(5) if np.count_nonzero(bins == k) >= 2]
    if len(anchors) < 2:
        return None
    t, offset = map(np.asarray, zip(*anchors))
    if np.max(np.abs(offset)) > .07 * dims[0]:
        return None
    shift = np.interp(GRID, t, offset)
    return (px + shift[:, None] * normal) / dims


# ---------- 2. correction ----------
def lateral_bias(user, detection):
    """User minus model x at shared heights: ([ys], [dx]) or None when they are different lines."""
    if user is None or detection is None or lane_distance(user, detection) is None:
        return None
    lo, hi = max(user[0][0], detection[0][0]), min(user[0][-1], detection[0][-1])
    ys = np.linspace(lo, hi, 7)
    dx = np.array([x_at(user, y) - x_at(detection, y) for y in ys])
    return None if np.max(np.abs(dx)) > MAX_BIAS else (ys.tolist(), dx.tolist())


def _pick(reference, profiles, margin=.12):
    ranked = sorted((d, i) for i, p in enumerate(profiles) if (d := lane_distance(reference, p)) is not None)
    if not ranked or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin):
        return None
    return profiles[ranked[0][1]]


def model_snap(xy, detection, bias):
    """Move the curve sideways onto detection + bias over the shared heights (held beyond)."""
    curve = _profile(xy)
    if curve is None:
        return None
    lo, hi = max(curve[0][0], detection[0][0]), min(curve[0][-1], detection[0][-1])
    heights = np.linspace(lo, hi, 9)
    offset = np.interp(heights, *bias) if bias else np.zeros(len(heights))
    delta = np.array([x_at(detection, y) - x_at(curve, y) for y in heights]) + offset
    if np.max(np.abs(delta)) > .03:
        return None
    out = xy.copy()
    out[:, 0] += np.interp(xy[:, 1], heights, delta)
    return out


def _across(gray, xy, offsets):
    """Image profiles across the curve: rows = every 2nd dense point, columns = normal offsets (px)."""
    dims = np.array(gray.shape[::-1], dtype=float)
    px = xy * dims
    normal = _normals(px)[::2]
    coords = px[::2, None, :] + offsets[None, :, None] * normal[:, None, :]
    return cv2.remap(gray, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)


def profile_refine(prev, prev_xy, gray, xy):
    """Slide the predicted curve sideways so the image across it matches the previous frame's.

    Unlike snapping to the paint centre this keeps the annotator's convention (paint edge,
    gap between double lines, curb). None when too few points have a distinctive match."""
    step, half = .5, 12
    t_off = np.arange(-half, half + step / 2, step)
    c_off = np.arange(-half - PROFILE_SHIFT, half + PROFILE_SHIFT + step / 2, step)
    template = _across(prev.astype(np.float32), prev_xy, t_off)
    current = _across(gray.astype(np.float32), xy, c_off)
    n, k = len(t_off), int(PROFILE_SHIFT / step)
    windows = np.lib.stride_tricks.sliding_window_view(current, n, axis=1)  # rows x (2k+1) x n
    valid = (template >= 0).all(axis=1) & (windows >= 0).all(axis=2).all(axis=1)
    a = template - template.mean(axis=1, keepdims=True)
    b = windows - windows.mean(axis=2, keepdims=True)
    ncc = np.einsum("rn,rsn->rs", a, b) / (np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=2) + 1e-6)
    best = np.argmax(ncc, axis=1)
    rows = np.arange(len(best))
    score = ncc[rows, best]
    # sub-sample peak
    left, right = ncc[rows, np.maximum(best - 1, 0)], ncc[rows, np.minimum(best + 1, 2 * k)]
    curvature = left - 2 * score + right
    frac = np.where((best > 0) & (best < 2 * k) & (curvature < 0), .5 * (left - right) / np.where(curvature < 0, curvature, -1), 0)
    shift = (best - k + frac) * step
    ok = valid & (score >= .85) & (template.std(axis=1) >= 6) & (np.abs(best - k) < k)
    need = max(8, int(.45 * len(rows)))
    if ok.sum() < need:
        return None
    t = GRID[::2]
    inliers = ok.copy()
    for _ in range(3):
        coef = np.polyfit(t[inliers], shift[inliers], 2 if inliers.sum() >= 12 else 1)
        inliers = ok & (np.abs(np.polyval(coef, t) - shift) <= 1.0)
        if inliers.sum() < need:
            return None
    dims = np.array(gray.shape[::-1], dtype=float)
    px = xy * dims
    move = np.clip(np.polyval(coef, GRID), -PROFILE_SHIFT, PROFILE_SHIFT)
    return (px + move[:, None] * _normals(px)) / dims


def labelled(xy, others):
    """Another lane in the frame lies on (most of) this curve."""
    inside = xy[_inside(xy)]
    if len(inside) < 6:
        return False
    for points in others:
        other = dense(points)
        if other is None:
            continue
        distance = np.linalg.norm((inside[:, None] - other) * [1, 9 / 16], axis=2)
        if np.mean(np.min(distance, axis=1) < .012) > .45:
            return True
    return False


def orient(xy, reference):
    """Flip a dense curve so its ends follow the reference's slot order."""
    if np.linalg.norm(xy[[0, -1]] - reference[[-1, 0]]) < np.linalg.norm(xy[[0, -1]] - reference[[0, -1]]):
        return xy[::-1].copy()
    return xy


def output_object(xy, fractions):
    points = sample((xy, GRID), np.asarray(fractions))
    points = points[_inside(points)]
    if len(points) < 2:
        return None
    x, y = points.T
    x1, x2 = max(0, x.min() - .004), min(1, x.max() + .004)
    y1, y2 = max(0, y.min() - .004), min(1, y.max() + .004)
    # Shrink by a hair so cx +/- w/2 never rounds past the image edge (label validation).
    return {"class_id": 2, "box": [(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1 - 2e-9, 1e-6), max(y2 - y1 - 2e-9, 1e-6)],
            "points": [[float(a), float(b), 2] for a, b in points] + [[0, 0, 0]] * (17 - len(points))}


def detections(image, infer_image):
    if infer_image is None:
        return []
    h, w = image.shape[:2]
    found = []
    for obj in infer_image(image, conf=MODEL_CONF, classes=(2,)):
        profile = lane_profile((np.asarray(obj["points"], dtype=float) / [w, h, 1]).tolist())
        if profile is not None:
            found.append(profile)
    return found


# ---------- request ----------
def start_state(seed, infer_image):
    """First call: the seed annotation becomes the tracked curve; measure its bias to the model."""
    curve = polyline(seed["points"])
    if curve is None:
        raise ValueError("車道線至少要有 2 個點且長度足夠")
    image, _ = load_gray(seed["image"])
    user = lane_profile(seed["points"])
    candidates = ([p] if (p := lane_profile(seed.get("base") or [])) else []) + detections(image, infer_image)
    match = _pick(user, candidates) if user else None
    return {"curve": sample(curve, GRID).tolist(), "fractions": curve[1].tolist(),
            "bias": lateral_bias(user, match) if match else None, "streak": 0, "image": seed["image"]}


def track_lane(req, infer_image):
    """req: state (from a previous chunk) or seed {image, points, base}; targets in tracking order,
    each {file, image, base (same-track lane or null), protected, removed, others: [{points, tid}]}.
    Returns items [{file, object, mode}], the state to continue from, and why it stopped (or null)."""
    state = req.get("state") or start_state(req["seed"], infer_image)
    xy = np.asarray(state["curve"], dtype=float)
    _, gray = load_gray(state["image"])
    items, reason, joined, explored = [], None, None, 0
    for target in req["targets"]:
        if target.get("removed"):
            reason = "removed"
            break
        try:
            image, next_gray = load_gray(target["image"])
        except (OSError, ValueError):
            reason = "unreadable"
            break
        explored += 1
        base = dense(target["base"]) if target.get("base") else None
        if target.get("protected") and base is not None:
            # A frame the user already fixed: trust it and carry on from there.
            xy, gray, state["streak"] = orient(base, xy), next_gray, 0
            state["image"] = target["image"]
            items.append({"file": target["file"], "mode": "kept"})
            continue
        predicted = normal_flow(gray, next_gray, xy)
        reference = predicted if predicted is not None else xy
        own = _profile(base) if base is not None else None
        found = detections(image, infer_image)
        neighbours = [p for o in target["others"] if (p := lane_profile(o["points"]))]
        found = [p for p in found if not any((d := lane_distance(n, p)) is not None and d < .26 for n in neighbours)]
        match = None
        ref_profile = _profile(reference)
        if ref_profile:
            if own and lane_distance(ref_profile, own) is not None:
                match = own
            else:
                match = _pick(ref_profile, found)
        moved = model_snap(reference, match, state["bias"]) if match else None
        mode = "model"
        if moved is None and predicted is not None:
            moved, mode = profile_refine(gray, xy, next_gray, predicted), "image"
            if moved is None:
                moved, mode = predicted, "flow"
        if moved is None:
            reason = "lost"
            break
        state["streak"] = state["streak"] + 1 if mode == "flow" else 0
        if state["streak"] > FLOW_ONLY_LIMIT:
            reason = "drift"
            break
        if np.mean(_inside(moved)) < .35:
            reason = "exit"
            break
        hit = next((o for o in target["others"] if labelled(moved, [o["points"]])), None)
        if hit is not None:
            reason, joined = "joined", hit.get("tid")
            break
        xy, gray = moved, next_gray
        state["image"] = target["image"]
        obj = output_object(xy, state["fractions"])
        if obj is None:
            reason = "exit"
            break
        if target.get("base"):
            before = sorted((round(x, 3), round(y, 3)) for x, y, v in target["base"][:15] if v)
            after = sorted((round(x, 3), round(y, 3)) for x, y, v in obj["points"][:15] if v)
            if before == after:
                items.append({"file": target["file"], "mode": "same"})
                continue
        items.append({"file": target["file"], "object": obj, "mode": mode})
    state["curve"] = xy.tolist()
    return {"items": items, "state": state, "reason": reason, "joined": joined, "explored": explored}
