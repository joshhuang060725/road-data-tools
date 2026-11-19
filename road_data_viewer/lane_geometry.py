"""Geometry shared by the lane tracker and the viewer's edited-row matching."""
from bisect import bisect_right
from statistics import median

LANE_CLASS = 2
LANE_ID_START = 1_000_000_000
LANE_SPLIT_ID_START = 2_000_000_000


def lane_profile(points):
    """Sorted (image y, image x) samples of a lane, independent of slot order."""
    samples = sorted((y, x) for x, y, v in points[:15] if v and 0 <= y <= 1)
    ys, xs = [], []
    for y, x in samples:
        if ys and y - ys[-1] < .001:
            continue
        ys.append(y)
        xs.append(x)
    return (ys, xs) if len(ys) >= 2 and ys[-1] - ys[0] >= .018 else None


def x_at(profile, y):
    ys, xs = profile
    i = min(len(ys) - 2, max(0, bisect_right(ys, y) - 1))
    t = (y - ys[i]) / (ys[i + 1] - ys[i])
    return xs[i] + (xs[i + 1] - xs[i]) * t


def lane_distance(a, b, shift=0.0):
    """Compare lateral separation at shared heights. Smaller is a better match."""
    if a is None or b is None:
        return None
    ay, by = a[0], b[0]
    lo, hi = max(ay[0], by[0]), min(ay[-1], by[-1])
    shared = hi - lo
    if shared < max(.016, .4 * min(ay[-1] - ay[0], by[-1] - by[0])):
        return None
    # Reject lines that only happen to approach one another at the vanishing point.
    errors = []
    for i in range(7):
        y = lo + shared * i / 6
        errors.append(abs(x_at(a, y) + shift - x_at(b, y)) / (.012 + .030 * y))
    if median(errors) > 1 or max(errors) > 1.55:
        return None
    return sum(errors) / len(errors)
