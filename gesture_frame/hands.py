"""MediaPipe Hand Landmarker wrapper: tracking, smoothing, finger states, debounced gestures."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .smoothing import OneEuro

# Gesture labels
FRAME = "FRAME"      # thumb + index extended, middle/ring curled -> frame corners
PEACE = "PEACE"      # index + middle                              -> next effect
THREE = "THREE"      # index + middle + ring                       -> previous effect
PALM = "PALM"        # four fingers open                           -> freeze / unfreeze
FIST = "FIST"        # everything closed                           -> dismiss
OTHER = "OTHER"

LOST_TIMEOUT = 0.45     # s a hand may disappear (e.g. edge-on mid-twist) before track drops
LABEL_DEBOUNCE = 0.10   # s a new gesture must persist before it becomes "stable"

_FINGERS = [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]  # tip, pip, mcp


def _d(p: np.ndarray, a: int, b: int) -> float:
    return float(np.hypot(p[a, 0] - p[b, 0], p[a, 1] - p[b, 1]))


def finger_states(p: np.ndarray):
    """-> ([thumb, index, middle, ring, pinky] extended?, [tip/mcp reach ratios of I, M, R, P])."""
    palm = _d(p, 5, 17) + 1e-6
    straight = _d(p, 4, 2) / (_d(p, 4, 3) + _d(p, 3, 2) + 1e-6)
    away = _d(p, 4, 5) / palm
    states = [straight > 0.72 and away > 0.60]
    ratios = []
    for tip, pip, mcp in _FINGERS:
        ratio = _d(p, tip, 0) / (_d(p, mcp, 0) + 1e-6)
        ratios.append(ratio)
        states.append(ratio > 1.34 and _d(p, tip, 0) > _d(p, pip, 0) * 1.03)
    return states, ratios


def classify(p: np.ndarray, fs: Sequence[bool], ratios: Sequence[float]) -> str:
    t, i, m, r, k = fs
    aperture = _d(p, 4, 8) / (_d(p, 5, 17) + 1e-6)
    # Multi-finger commands checked FIRST so FRAME can never intercept PEACE / THREE / PALM.
    if t and i and m and r and k:
        return PALM
    if i and m and r and not k:
        return THREE
    if i and m and not r and not k:
        return PEACE
    # FRAME (open thumb+index OR pinched thumb+index for a 3-corner triangle):
    # middle & ring must not be extended.
    others_curled = not m and not r and ratios[1] < 1.55 and ratios[2] < 1.55
    index_out = ratios[0] > 1.18 and _d(p, 8, 0) > _d(p, 6, 0) * 1.02
    if others_curled and index_out and ((t and i) or aperture < 0.65):
        return FRAME
    if not (t or i or m or r or k):
        return FIST
    return OTHER


class Hand:
    """A tracked hand: One-Euro smoothed landmarks + time-debounced gesture label."""

    def __init__(self, hid: int, pts: np.ndarray, now: float, height: float):
        self.id = hid
        self._h = float(height)
        self._filter = OneEuro(min_cutoff=2.5, beta=40.0)  # coords in "frame heights"
        self.pts = pts.copy()
        self.raw = pts.copy()
        self.visible = True
        self.last_seen = now
        self.fingers = [False] * 5
        self.ratios = [0.0] * 4
        self.raw_label = OTHER
        self.label = OTHER
        self.label_since = now
        self._cand: Optional[str] = None
        self._cand_since = now
        self._bad_since: Optional[float] = None
        self.update(pts, now)

    @property
    def wrist(self) -> np.ndarray:
        return self.pts[0]

    @property
    def palm_size(self) -> float:
        return _d(self.pts, 5, 17)

    def pose_lost(self, now: float, grace: float = 0.08) -> bool:
        """True once the raw pose has stopped being FRAME for longer than `grace` seconds
        (shorter blips are ignored so the frame never stutters on a flickery classification)."""
        return self._bad_since is not None and now - self._bad_since > grace

    def update(self, raw: np.ndarray, now: float):
        self.raw = raw
        self.pts = self._filter(raw / self._h, now) * self._h
        self.visible = True
        self.last_seen = now
        self.fingers, self.ratios = finger_states(self.pts)
        self.raw_label = classify(self.pts, self.fingers, self.ratios)
        if self.raw_label == FRAME:
            self._bad_since = None
        elif self._bad_since is None:
            self._bad_since = now
        self._debounce(now)

    def coast(self, now: float):
        """Hand not detected this frame: keep last pose, keep (debounced) label."""
        self.visible = False
        self._debounce(now)

    def _debounce(self, now: float):
        if self.raw_label == self.label:
            self._cand = None
        elif self._cand != self.raw_label:
            self._cand = self.raw_label
            self._cand_since = now
        elif now - self._cand_since >= LABEL_DEBOUNCE:
            self.label = self.raw_label
            self.label_since = now
            self._cand = None


class HandTracker:
    """MediaPipe Hand Landmarker (Tasks API, VIDEO mode) + persistent smoothed tracks."""

    def __init__(self, model_path: str, num_hands: int = 2):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._tracks: List[Hand] = []
        self._next_id = 0
        self._last_ts = 0

    def close(self):
        self._landmarker.close()

    def detect(self, rgb_small: np.ndarray, width: int, height: int, now: float) -> List[np.ndarray]:
        mp = self._mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
        ts = int(now * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        dets = []
        for lms in result.hand_landmarks:
            dets.append(np.array([[l.x * width, l.y * height] for l in lms], dtype=np.float64))
        return dets

    def update(self, rgb_small: np.ndarray, width: int, height: int, now: float) -> List[Hand]:
        return self.associate(self.detect(rgb_small, width, height, now), width, height, now)

    def associate(self, dets: List[np.ndarray], width: int, height: int, now: float) -> List[Hand]:
        tracks = self._tracks
        pairs = []
        for ti, tr in enumerate(tracks):
            for di, d in enumerate(dets):
                pairs.append((float(np.hypot(*(tr.pts[0] - d[0]))), ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:
            if dist > 0.45 * width:
                break
            if ti in used_t or di in used_d:
                continue
            tracks[ti].update(dets[di], now)
            used_t.add(ti)
            used_d.add(di)
        for ti, tr in enumerate(tracks):
            if ti not in used_t:
                tr.coast(now)
        for di, d in enumerate(dets):
            if di not in used_d:
                tracks.append(Hand(self._next_id, d, now, height))
                self._next_id += 1
        self._tracks = [t for t in tracks if now - t.last_seen <= LOST_TIMEOUT][-4:]
        return list(self._tracks)
