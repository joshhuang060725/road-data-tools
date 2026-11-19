"""Monocular ground-plane camera model fitted from road calibration points.

Model: pinhole with the principal point at the image centre, one-parameter
division distortion (undistorted = distorted / (1 + k*r^2) in focal-normalised
coordinates), camera at `height_m` above a flat road, rotated by yaw/pitch/roll.

World frame: x right, y up, z forward along the road, origin on the road
directly below the camera; metres.

    python camera_model.py calibration/sensing_front.json          # fit and print residuals
    python camera_model.py calibration/sensing_front.json --dump   # also write <name>.fitted.json

The .fitted.json holds the fitted parameters (at the calibration resolution) so the
standard-library viewer can draw the ground grid without numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def rotation(yaw, pitch, roll):
    """Level camera frame (x right, y down, z forward) -> camera frame."""
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch),
                              math.sin(pitch), math.cos(roll), math.sin(roll))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


@dataclass
class CameraModel:
    width: int
    height: int
    f: float
    k: float
    height_m: float
    yaw: float
    pitch: float
    roll: float
    z_min: float = 2.0
    z_max: float = 80.0
    car_bottom_height_m: float = 0.0

    @property
    def R(self):
        return rotation(self.yaw, self.pitch, self.roll)

    def scaled(self, width, height):
        """Same camera at another resolution with the same aspect ratio."""
        if abs(width / height - self.width / self.height) > 1e-3:
            raise ValueError("Aspect ratio differs from calibration")
        s = width / self.width
        return CameraModel(**{**asdict(self), "width": width, "height": height, "f": self.f * s})

    def with_pitch_offset(self, degrees):
        """Same camera tilted by an extra pitch (positive = nose down/horizon moves up)."""
        return CameraModel(**{**asdict(self), "pitch": self.pitch + math.radians(degrees)})

    def fingerprint(self):
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    # ---------- image -> world ----------
    def rays(self, px):
        """Distorted pixels (N,2) -> unit-free rays in the level frame (x right, y down, z fwd)."""
        px = np.asarray(px, float).reshape(-1, 2)
        d = (px - [self.width / 2, self.height / 2]) / self.f
        u = d / (1 + self.k * (d ** 2).sum(1, keepdims=True))
        cam = np.c_[u, np.ones(len(u))]
        return cam @ self.R  # R^T applied to each row

    def to_ground(self, px, plane_height=0.0):
        """Pixels -> (N,2) [x, z] on the plane `plane_height` m above the road, plus validity.

        Invalid when the ray does not descend to the plane (at/above horizon)
        or the hit lies outside [z_min, z_max]. Nothing is clamped.
        """
        r = self.rays(px)
        drop = self.height_m - plane_height
        down = r[:, 1] > 1e-9
        t = np.where(down, drop / np.where(down, r[:, 1], 1), np.nan)
        xz = np.c_[r[:, 0] * t, r[:, 2] * t]
        ok = down & (xz[:, 1] >= self.z_min) & (xz[:, 1] <= self.z_max)
        return xz, ok

    def height_above_ground(self, px, xz):
        """Height (m) of image point `px` on the vertical line through ground point `xz`."""
        r = self.rays(px)
        xz = np.asarray(xz, float).reshape(-1, 2)
        # closest approach of the ray to the vertical line, measured along horizontal distance
        horiz = np.hypot(r[:, 0], r[:, 2])
        t = np.hypot(xz[:, 0], xz[:, 1]) / np.maximum(horiz, 1e-9)
        return self.height_m - t * r[:, 1]

    # ---------- world -> image ----------
    def project(self, xyz):
        """World points (N,3) [x, y up, z] -> distorted pixels (N,2) and in-front mask."""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        level = np.c_[xyz[:, 0], self.height_m - xyz[:, 1], xyz[:, 2]]
        cam = level @ self.R.T
        front = cam[:, 2] > 1e-6
        u = cam[:, :2] / np.where(front, cam[:, 2], 1)[:, None]
        # invert division model k*ru*rd^2 - rd + ru = 0  ->  rd/ru = 2 / (1 + sqrt(1 - 4k ru^2))
        disc = 1 - 4 * self.k * (u ** 2).sum(1)
        scale = 2 / (1 + np.sqrt(np.maximum(disc, 0)))
        px = u * scale[:, None] * self.f + [self.width / 2, self.height / 2]
        return px, front & (disc >= 0)

    def torch_params(self):
        """Constants for the differentiable projection in car_rigid.py."""
        return dict(f=self.f, k=self.k, h=self.height_m, R=self.R, c=(self.width / 2, self.height / 2))

    def horizon_y(self, x=None):
        """Image row of the horizon at column x (distortion ignored near the centre)."""
        x = self.width / 2 if x is None else x
        far, _ = self.project([[0, 0, 1e5]])
        return float(far[0, 1])


# ---------- fitting ----------
def _residuals(p, img, world, width, height):
    f, k, h, yaw, pitch, roll = p
    d = (img - [width / 2, height / 2]) / f
    meas = d / (1 + k * (d ** 2).sum(1, keepdims=True))
    level = np.c_[world[:, 0], np.full(len(world), h), world[:, 1]]
    cam = level @ rotation(yaw, pitch, roll).T
    pred = cam[:, :2] / cam[:, 2:]
    return ((meas - pred) * f).ravel()


def fit(img, world, width, height, iters=200):
    """Levenberg-Marquardt over f, k, camera height, yaw, pitch, roll (pixel residuals)."""
    p = np.array([0.9 * width, 0.0, 1.2, 0.0, 0.0, 0.0])
    lam = 1e-3
    cost = (_residuals(p, img, world, width, height) ** 2).sum()
    for _ in range(iters):
        r = _residuals(p, img, world, width, height)
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            step = 1e-6 * max(1.0, abs(p[j]))
            q = p.copy(); q[j] += step
            J[:, j] = (_residuals(q, img, world, width, height) - r) / step
        A, g = J.T @ J, J.T @ r
        while True:
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            new = p + delta
            new_cost = (_residuals(new, img, world, width, height) ** 2).sum()
            if new_cost < cost:
                p, cost, lam = new, new_cost, lam / 3
                break
            lam *= 4
            if lam > 1e12:
                return p
        if np.abs(delta).max() < 1e-10:
            break
    return p


def load(path: Path, width=None, height=None, refine=True) -> CameraModel:
    """Fit the camera from a calibration JSON, optionally rescaled to the dataset resolution."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    pts = [p for p in spec["points"] if not p.get("exclude")]
    img = np.array([p["px"] for p in pts], float)
    world = np.array([p["world"] for p in pts], float)
    w, h = spec["points_resolution"]
    f, k, hm, yaw, pitch, roll = fit(img, world, w, h)
    ref = spec.get("refinement", {}) if refine else {}
    z_min, z_max = spec.get("valid_range_m", [2.0, 80.0])
    cam = CameraModel(w, h, float(f), float(k), float(hm), float(yaw),
                      float(pitch + math.radians(ref.get("pitch_offset_deg", 0.0))), float(roll),
                      z_min, z_max, float(ref.get("car_bottom_height_m", 0.0)))
    return cam.scaled(width, height) if width else cam


def report(path: Path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    cam = load(path)
    print(json.dumps({k: (round(math.degrees(v), 3) if k in ("yaw", "pitch", "roll") else
                          round(v, 4) if isinstance(v, float) else v)
                      for k, v in asdict(cam).items()}, indent=1))
    print(f"horizon row at centre: {cam.horizon_y():.1f} / {cam.height}")
    raw = load(path, refine=False)
    print("residuals of the plain fit (refinement shifts far points, see pitch_offset_deg)")
    print("point            px err   ground err (dx, dz) m   with refinement dz")
    for p in spec["points"]:
        px, _ = raw.project([[p["world"][0], 0, p["world"][1]]])
        xz, _ = raw.to_ground([p["px"]])
        xr, _ = cam.to_ground([p["px"]])
        e = np.linalg.norm(px[0] - p["px"])
        tag = f"  [excluded: {p['exclude']}]" if p.get("exclude") else ""
        print(f"{str(p['world']):10s} {e:8.1f}   {xz[0,0]-p['world'][0]:+6.2f} {xz[0,1]-p['world'][1]:+6.2f}"
              f"            {xr[0,1]-p['world'][1]:+6.2f}{tag}")


def fitted_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.stem + ".fitted.json")


def dump(path: Path) -> Path:
    """Write the fitted model next to the calibration (viewer reads it without numpy)."""
    path = Path(path)
    cam = load(path)
    out = fitted_path(path)
    data = {**asdict(cam), "source": path.name,
            "source_sha1": hashlib.sha1(path.read_bytes()).hexdigest()[:12],
            "model": "pinhole + division distortion; see camera_model.py",
            "horizon_y": round(cam.horizon_y(), 2)}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--dump", action="store_true", help="write <calibration>.fitted.json for the viewer")
    args = parser.parse_args()
    report(args.calibration)
    if args.dump:
        print(f"wrote {dump(args.calibration)}")
