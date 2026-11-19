"""Per-frame camera pitch correction from lane parallelism, with CAN fallback.

The static calibration assumes a fixed camera pitch, but the body pitches when
braking/accelerating and the road slope changes; far-range distance is very
sensitive to that (0.1 deg ~ 5 m at 70 m). For each frame:

  lanes   - straight lane polylines must be parallel on the road plane. With
            pitch error the lateral slope of each lane grows linearly with its
            lateral offset (kappa); kappa is linear in the pitch offset, so two
            evaluations give the zero crossing. Raw values are noisy (~0.1 deg
            frame to frame) and are smoothed with a centred rolling median.
  can     - frames without enough lanes: offset = c0 + c1 * longitudinal accel
            (c1 from calibration JSON, c0 fitted per package on lane frames).
  static  - neither available: 0.

Sign: positive offset = camera tilted further down (horizon moves up in the image),
which is what braking (negative acceleration) does.
"""
from __future__ import annotations

import numpy as np

PROBE_DEG = 0.5
MAX_ABS_DEG = 2.0


def _lane_lines(cam, lanes):
    out = []
    for p in lanes:
        g, ok = cam.to_ground(p)
        g = g[ok]
        g = g[(g[:, 1] > 5) & (g[:, 1] < 30)]
        if len(g) < 5 or np.ptp(g[:, 1]) < 8:
            continue
        b, a = np.polyfit(g[:, 1], g[:, 0], 1)
        out.append((a + b * 8.0, b))
    return np.array(out)


def _kappa(cam, lanes):
    lines = _lane_lines(cam, lanes)
    if len(lines) < 2 or np.ptp(lines[:, 0]) < 2.5:
        return None
    return np.polyfit(lines[:, 0], lines[:, 1], 1)[0]


def raw_offsets(cam, frames_lanes):
    """frames_lanes: list (per frame) of lists of (N,2) lane pixel arrays -> degrees or nan."""
    lo, hi = cam.with_pitch_offset(-PROBE_DEG), cam.with_pitch_offset(PROBE_DEG)
    out = np.full(len(frames_lanes), np.nan)
    for i, lanes in enumerate(frames_lanes):
        if len(lanes) < 2:
            continue
        k0, k1 = _kappa(lo, lanes), _kappa(hi, lanes)
        if k0 is None or k1 is None or k1 == k0:
            continue
        value = -PROBE_DEG + (0 - k0) * (2 * PROBE_DEG) / (k1 - k0)
        if abs(value) <= MAX_ABS_DEG:
            out[i] = value
    return out


def rolling_median(x, half_window, min_count):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        s = x[max(0, i - half_window): i + half_window + 1]
        s = s[~np.isnan(s)]
        if len(s) >= min_count:
            out[i] = np.median(s)
    return out


def combine(raw, accel, slope_deg_per_mps2, half_window=15, min_count=5):
    """-> offsets (deg), sources (list of str), stats dict."""
    smooth = rolling_median(raw, half_window, min_count)
    acc = rolling_median(np.asarray(accel, float), half_window, 3) if accel is not None else np.full(len(raw), np.nan)
    both = ~np.isnan(smooth) & ~np.isnan(acc)
    c0 = float(np.median(smooth[both] - slope_deg_per_mps2 * acc[both])) if both.sum() >= 30 else 0.0
    offsets, sources = np.zeros(len(raw)), []
    for i in range(len(raw)):
        if not np.isnan(smooth[i]):
            offsets[i], src = smooth[i], "lanes"
        elif not np.isnan(acc[i]):
            offsets[i], src = c0 + slope_deg_per_mps2 * acc[i], "can"
        else:
            src = "static"
        sources.append(src)
    offsets = np.clip(offsets, -MAX_ABS_DEG, MAX_ABS_DEG)
    stats = {"can_offset_c0_deg": round(c0, 3),
             "pairs_smooth_lane_vs_accel": [[round(float(a), 3), round(float(s), 3)]
                                            for a, s in zip(acc[both][::10], smooth[both][::10])]}
    return offsets, sources, stats
