"""Virtual frame: a free-form polygon whose corners ARE the fingertips.

Corners (in order):  A.index -> B.index -> B.thumb -> A.thumb   (A = hand on the left, B = right)

* natural pose  -> a quadrilateral that follows every fingertip (move / stretch / skew / rotate)
* twist a hand  -> the thumb/index swap sides, edges cross and the shape becomes a bow-tie
* pinch a hand  -> its thumb and index tips meet, so a corner merges and the shape is a triangle
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np


def polygon_from_hands(a, b) -> np.ndarray:
    """(4, 2) corner array from hand A (left) and hand B (right) landmarks (21x2 each)."""
    return np.array([a[8], b[8], b[4], a[4]], dtype=np.float64)


def reduced_polygon(verts: np.ndarray, merge_dist: float) -> np.ndarray:
    """Merge adjacent corners closer than `merge_dist` (e.g. pinched thumb+index) -> 3 or 4 corners."""
    pts: List[np.ndarray] = []
    for v in verts:
        if pts and np.linalg.norm(v - pts[-1]) <= merge_dist:
            pts[-1] = 0.5 * (pts[-1] + v)
        else:
            pts.append(v.copy())
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) <= merge_dist:
        pts[0] = 0.5 * (pts[0] + pts[-1])
        pts.pop()
    return np.array(pts, dtype=np.float64)


def _seg_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> Optional[np.ndarray]:
    """Intersection point of open segments (p1,p2) and (p3,p4), or None if they do not cross."""
    r = p2 - p1
    s = p4 - p3
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-6:
        return None
    qp = p3 - p1
    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    if 0.02 < t < 0.98 and 0.02 < u < 0.98:
        return p1 + t * r
    return None


def twist_intersection(poly: np.ndarray) -> Optional[np.ndarray]:
    """Crossing point if two non-adjacent edges intersect (a twisted bow-tie), else None."""
    if len(poly) < 4:
        return None
    hit = _seg_intersect(poly[0], poly[1], poly[2], poly[3])
    if hit is not None:
        return hit
    return _seg_intersect(poly[1], poly[2], poly[3], poly[0])


def is_twisted(poly: np.ndarray) -> bool:
    """True when two non-adjacent edges cross (a bow-tie)."""
    return twist_intersection(poly) is not None


class VirtualFrame:
    """The AR window. Corner positions come from already One-Euro-smoothed fingertips."""

    DISMISS_TIME = 0.45

    def __init__(self, verts: np.ndarray, now: float, effect_idx: int = 0):
        self.verts = np.array(verts, dtype=np.float64)
        self.effect_idx = effect_idx
        self.ids: Optional[Tuple[int, int]] = None   # track ids of hands A and B
        self.merge_dist = 30.0
        self.tracking = True
        self.frozen = False
        self.created = now
        self.fx_changed = -10.0
        self.dismiss_t0: Optional[float] = None
        self._catchup = 0.0

    # --- geometry ---------------------------------------------------------------
    def begin_tracking(self, now: float):
        """Re-engage after being locked: glide to the new fingertips instead of jumping."""
        self.tracking = True
        self._catchup = 0.35

    def update_target(self, verts: np.ndarray, now: float, dt: float = 1 / 30):
        verts = np.asarray(verts, dtype=np.float64)
        if self._catchup > 0.0:
            k = 1.0 - math.exp(-dt / 0.07)
            verts = self.verts + (verts - self.verts) * k
            self._catchup = max(0.0, self._catchup - dt)
        self.verts = verts

    @property
    def centroid(self) -> np.ndarray:
        return self.verts.mean(axis=0)

    def display_verts(self, now: float) -> np.ndarray:
        """Corner positions incl. the dismiss animation (collapse to the centre)."""
        v = self.verts
        if self.dismiss_t0 is not None:
            p = min(1.0, (now - self.dismiss_t0) / self.DISMISS_TIME)
            ease = p * p * (3 - 2 * p)
            c = v.mean(axis=0)
            v = c + (v - c) * max(0.0, 1.0 - ease)
        return v

    def display_poly(self, now: float) -> np.ndarray:
        """Display polygon (3 or 4 corners, incl. dismiss collapse)."""
        return reduced_polygon(self.display_verts(now), self.merge_dist)

    def corners(self) -> np.ndarray:
        return reduced_polygon(self.verts, self.merge_dist)

    # --- lifecycle ---------------------------------------------------------------
    @property
    def dismissing(self) -> bool:
        return self.dismiss_t0 is not None

    def dismiss(self, now: float):
        if self.dismiss_t0 is None:
            self.dismiss_t0 = now
            self.tracking = False

    def dismissed(self, now: float) -> bool:
        return self.dismiss_t0 is not None and now - self.dismiss_t0 >= self.DISMISS_TIME
