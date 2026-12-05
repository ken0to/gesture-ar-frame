"""Compositing of the effect inside the dynamic 3/4-corner or twisted polygon + sci-fi HUD."""

from __future__ import annotations

import math
from typing import List

import cv2
import numpy as np

from .controller import Controller, UIInfo
from .effects import Effect, set_reference
from .geometry import VirtualFrame, twist_intersection

MAX_PATCH_SIDE = 1280  # longest side (px) before downscaling the ROI
GRID_SNAP = 48         # snap ROI origin so pixel/ASCII/Matrix/Hologram grids never crawl

# BGR palette
CYAN = (255, 225, 40)
CYAN_DIM = (140, 105, 15)
AMBER = (0, 175, 255)
MAGENTA = (255, 60, 220)
GREEN = (110, 255, 120)
WHITE = (255, 255, 255)
ICE = (255, 205, 130)
RED = (80, 80, 255)
GREY = (150, 135, 100)

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA


# =============================================================================== compositing
def composite_effect(src: np.ndarray, out: np.ndarray, poly: np.ndarray, effect: Effect,
                     t: float, vf: VirtualFrame = None, flash: float = 0.0,
                     max_side: int = MAX_PATCH_SIDE) -> None:
    """Apply `effect` strictly inside `poly` (3-corner triangle, 4-corner quad, or self-intersecting
    twisted bow-tie) and composite into `out` in place. Pixels outside `poly` are never touched."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return
    H, W = src.shape[:2]
    set_reference(W, H)

    raw_x0 = int(math.floor(float(poly[:, 0].min())))
    raw_y0 = int(math.floor(float(poly[:, 1].min())))
    raw_x1 = int(math.ceil(float(poly[:, 0].max()))) + 1
    raw_y1 = int(math.ceil(float(poly[:, 1].max()))) + 1
    if raw_x1 <= 0 or raw_y1 <= 0 or raw_x0 >= W or raw_y0 >= H:
        return

    x0 = max(0, (max(0, raw_x0) // GRID_SNAP) * GRID_SNAP)
    y0 = max(0, (max(0, raw_y0) // GRID_SNAP) * GRID_SNAP)
    x1 = min(W, max(x0 + 1, raw_x1))
    y1 = min(H, max(y0 + 1, raw_y1))
    rw, rh = x1 - x0, y1 - y0
    if rw < 4 or rh < 4:
        return

    mask = np.zeros((rh, rw), np.uint8)
    pts = np.round((poly - np.array([x0, y0], np.float64)) * 16.0).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_8, 4)  # even-odd fill handles quads, triangles & bow-ties
    if not mask.any():
        return

    roi = src[y0:y1, x0:x1]
    scale = min(1.0, max_side / max(rw, rh))
    if scale < 1.0:
        pw, ph = max(32, int(round(rw * scale))), max(32, int(round(rh * scale)))
        work = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
    else:
        work, work_mask = roi, mask

    effect.origin = (x0, y0)
    effect.mask = work_mask
    try:
        fx = effect.apply(work, t)
    finally:
        effect.origin = (0, 0)
        effect.mask = None

    if fx.shape[:2] != (rh, rw):
        fx = cv2.resize(fx, (rw, rh), interpolation=cv2.INTER_LINEAR)
    if flash > 0.0:
        fx = cv2.convertScaleAbs(fx, alpha=1.0, beta=130.0 * flash)

    np.copyto(out[y0:y1, x0:x1], fx, where=(mask > 0)[:, :, None])


# =============================================================================== HUD helpers
def _c(color, k=1.0):
    return tuple(int(min(255, v * k)) for v in color)


def _text(img, s, org, scale, color, th=1, font=FONT):
    cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, color, th, AA)


def _dim(img, x0, y0, x1, y1, k=0.5):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * k).astype(np.uint8)


def _line(img, a, b, color, th=1):
    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, th, AA)


def _dashed(img, a, b, color, th=1, dash=10.0, gap=7.0, phase=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    if length < 1:
        return
    d = (b - a) / length
    p = -(phase % (dash + gap))
    while p < length:
        s, e = max(p, 0.0), min(p + dash, length)
        if e > s:
            _line(img, a + d * s, a + d * e, color, th)
        p += dash + gap


class Hud:
    def __init__(self, effect_names: List[str]):
        self.names = effect_names
        self.show = True
        self.help = True
        self.debug = False

    # ---------------------------------------------------------------- main entry
    def draw(self, out: np.ndarray, ctrl: Controller, ui: UIInfo, hands, stats: dict, now: float):
        H, W = out.shape[:2]
        s = H / 720.0
        layer = np.zeros_like(out)

        if self.show and self.debug:
            self._hands_debug(layer, hands, s)
        f = ctrl.frame
        if f is not None:
            self._frame(out, layer, f, ctrl, now, s)
        if ui.preview is not None:
            self._preview(layer, ui, s, now)
        for r in ui.rings:
            self._ring(layer, r, s)
        if self.show:
            self._panels(out, layer, ctrl, hands, stats, now, s)
            self._toast(layer, ctrl, now, s)

        small = cv2.resize(layer, (max(1, W // 4), max(1, H // 4)), interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(small, (0, 0), 2.2)
        glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
        out[:] = cv2.add(out, cv2.convertScaleAbs(glow, alpha=2.2))
        out[:] = cv2.add(out, layer)

    # ---------------------------------------------------------------- hands (debug only, off by default)
    def _hands_debug(self, layer, hands, s):
        for h in hands:
            frame_pose = h.label == "FRAME"
            line_c = _c(CYAN, 0.75 if frame_pose else 0.40)
            if not h.visible:
                line_c = _c(AMBER, 0.35)
            for a, b in HAND_LINKS:
                _line(layer, h.pts[a], h.pts[b], line_c, 1)
            for i in range(21):
                cv2.circle(layer, (int(h.pts[i, 0]), int(h.pts[i, 1])), 2, _c(WHITE, 0.55), -1, AA)
            for i, tag in ((4, "T"), (8, "I")):
                p = (int(h.pts[i, 0]), int(h.pts[i, 1]))
                cv2.circle(layer, p, int(7 * s), AMBER if frame_pose else _c(CYAN, 0.5), 1, AA)
                _text(layer, tag, (p[0] + 10 * s, p[1] - 6 * s), 0.42 * s, AMBER)
            bits = "".join("1" if x else "0" for x in h.fingers)
            _text(layer, "%s raw=%s %s" % (h.label, h.raw_label, bits),
                  (h.pts[0, 0] - 50 * s, h.pts[0, 1] + 28 * s), 0.40 * s, MAGENTA)

    # ---------------------------------------------------------------- the frame
    def _frame(self, out, layer, f: VirtualFrame, ctrl: Controller, now, s):
        H, W = out.shape[:2]
        poly = f.display_poly(now)
        n = len(poly)
        if n < 2:
            return

        if f.dismissing:
            color, state = RED, "DISMISSING"
        elif f.frozen:
            color, state = ICE, "FROZEN"
        elif f.tracking:
            color, state = CYAN, "TRACKING"
        else:
            color, state = AMBER, "LOCKED"
        flicker = 0.88 + 0.12 * math.sin(now * 9.0)

        pts_i = np.round(poly).astype(np.int32)
        # dark under-stroke keeps the frame crisp on bright footage
        cv2.polylines(out, [pts_i], True, (0, 0, 0), max(2, int(3 * s) + 1), AA)
        cv2.polylines(layer, [pts_i], True, _c(color, 0.85 * flicker), max(1, int(2 * s)), AA)

        # subtle corner accents along incident edges (no dots on fingertips -> clean hands)
        if n >= 3:
            for i in range(n):
                c = poly[i]
                for nb in (poly[(i + 1) % n], poly[(i - 1) % n]):
                    d = nb - c
                    elen = float(np.linalg.norm(d))
                    if elen < 6:
                        continue
                    L = float(np.clip(0.16 * elen, 8 * s, 26 * s))
                    _line(layer, c, c + (d / elen) * L, _c(WHITE, 0.9), max(2, int(2.5 * s)))

        # crossing node when twisted into a bow-tie, otherwise subtle centre reticle
        hit = twist_intersection(poly) if n == 4 else None
        if hit is not None:
            hp = (int(round(hit[0])), int(round(hit[1])))
            cv2.circle(out, hp, int(6 * s) + 1, (0, 0, 0), -1, AA)
            cv2.circle(layer, hp, int(5 * s), AMBER, -1, AA)
            cv2.circle(layer, hp, int(2 * s), WHITE, -1, AA)
        elif n >= 3 and not f.dismissing:
            cx, cy = float(poly[:, 0].mean()), float(poly[:, 1].mean())
            r = 6 * s
            _line(layer, (cx - r, cy), (cx + r, cy), _c(color, 0.55))
            _line(layer, (cx, cy - r), (cx, cy + r), _c(color, 0.55))

        # labels (placed away from side panels, with subtle dark backing for legibility)
        if self.show:
            fx = "FX %02d/%02d  %s" % (f.effect_idx + 1, len(self.names), self.names[f.effect_idx])
            (fw, fh_t), _ = cv2.getTextSize(fx, FONT_B, 0.52 * s, 1)
            min_x = 240 * s
            max_x = W - (355 * s if self.help else 20 * s) - fw
            cx_mid = float(poly[:, 0].mean())
            tx = float(np.clip(cx_mid - fw / 2, min_x, max(min_x, max_x)))
            ty = max(64 * s, float(poly[:, 1].min()) - 14 * s)
            _dim(out, tx - 8 * s, ty - fh_t - 5 * s, tx + fw + 8 * s, ty + 6 * s, 0.42)
            _text(layer, fx, (tx, ty), 0.52 * s, color, 1, FONT_B)

            shape = "TWISTED" if hit is not None else ("%d-PT TRI" % n if n == 3 else "4-PT QUAD")
            info = "%s  [%s]" % (shape, state)
            (iw, ih_t), _ = cv2.getTextSize(info, FONT, 0.44 * s, 1)
            bx = float(np.clip(cx_mid - iw / 2, 16 * s, W - iw - 16 * s))
            by = min(H - 30 * s, float(poly[:, 1].max()) + 24 * s)
            _dim(out, bx - 7 * s, by - ih_t - 4 * s, bx + iw + 7 * s, by + 5 * s, 0.42)
            _text(layer, info, (bx, by), 0.44 * s, _c(color, 0.9))

    def _preview(self, layer, ui: UIInfo, s, now):
        q = ui.preview
        n = len(q)
        for i in range(n):
            _dashed(layer, q[i], q[(i + 1) % n], _c(AMBER, 0.9), 2, 12 * s, 8 * s, now * 40)

    def _ring(self, layer, ring, s):
        col = {"acquire": CYAN, "freeze": ICE, "dismiss": RED}.get(ring.kind, WHITE)
        p = (int(ring.pos[0]), int(ring.pos[1] - 60 * s))
        rad = int(24 * s)
        cv2.circle(layer, p, rad, _c(col, 0.3), 2, AA)
        cv2.ellipse(layer, p, (rad, rad), -90, 0, 360 * float(ring.frac), col, max(3, int(4 * s)), AA)
        _text(layer, ring.text, (p[0] - 62 * s, p[1] - rad - 10 * s), 0.5 * s, col)

    # ---------------------------------------------------------------- panels
    def _panels(self, out, layer, ctrl: Controller, hands, stats, now, s):
        H, W = out.shape[:2]
        f = ctrl.frame

        # top bar
        _dim(out, 0, 0, W, 40 * s, 0.45)
        _line(layer, (0, 40 * s), (W, 40 * s), _c(CYAN, 0.55))
        _text(layer, "GESTURE//FRAME", (16 * s, 27 * s), 0.7 * s, CYAN, 1, FONT_B)
        _text(layer, "AR VISION CORE  v1.0", (205 * s, 27 * s), 0.45 * s, GREY)
        n_vis = sum(1 for h in hands if h.visible)
        st = "STANDBY"
        if f is not None:
            st = "FROZEN" if f.frozen else ("TRACKING" if f.tracking else "LOCKED")
        info = "STATE %s   HANDS %d   FPS %4.1f   LAT %4.1fms" % (st, n_vis, stats.get("fps", 0.0), stats.get("ms", 0.0))
        (tw, _), _ = cv2.getTextSize(info, FONT, 0.5 * s, 1)
        _text(layer, info, (W - tw - 16 * s, 26 * s), 0.5 * s, _c(CYAN, 0.9))
        cv2.circle(layer, (int(W - tw - 32 * s), int(21 * s)), int(4 * s),
                   GREEN if n_vis else AMBER, -1, AA)

        # filter bank
        rows = len(self.names)
        x0, y0, rw = 14 * s, 56 * s, 214 * s
        _dim(out, x0, y0, x0 + rw, y0 + 30 * s + rows * 23 * s, 0.5)
        _line(layer, (x0, y0), (x0 + rw, y0), _c(CYAN, 0.5))
        _text(layer, "FILTER BANK", (x0 + 8 * s, y0 + 19 * s), 0.5 * s, CYAN, 1, FONT_B)
        for i, name in enumerate(self.names):
            y = y0 + 30 * s + i * 23 * s
            active = i == ctrl.effect_idx
            if active:
                cv2.rectangle(layer, (int(x0 + 4 * s), int(y)), (int(x0 + rw - 4 * s), int(y + 21 * s)),
                              _c(CYAN, 0.22), -1)
                cv2.rectangle(layer, (int(x0 + 4 * s), int(y)), (int(x0 + 7 * s), int(y + 21 * s)), CYAN, -1)
            _text(layer, "%02d" % (i + 1), (x0 + 14 * s, y + 15 * s), 0.42 * s, CYAN if active else GREY)
            _text(layer, name, (x0 + 42 * s, y + 15 * s), 0.45 * s, WHITE if active else _c(GREY, 0.95))

        # gesture legend
        if self.help:
            lw, lh = 322 * s, 150 * s
            lx, ly = W - lw - 14 * s, 56 * s
            _dim(out, lx, ly, lx + lw, ly + lh, 0.5)
            _line(layer, (lx, ly), (lx + lw, ly), _c(CYAN, 0.5))
            _text(layer, "GESTURE MAP", (lx + 8 * s, ly + 19 * s), 0.5 * s, CYAN, 1, FONT_B)
            entries = [("2 HANDS  THUMB+INDEX", "QUAD / PINCH=TRI / TWIST=BOW-TIE"),
                       ("PEACE  (index+middle)", "NEXT FILTER"),
                       ("3 FINGERS", "PREVIOUS FILTER"),
                       ("OPEN PALM  hold 1s", "FREEZE / UNFREEZE POSITION"),
                       ("FIST  hold 1s", "DISMISS FRAME")]
            for i, (a, b) in enumerate(entries):
                y = ly + 40 * s + i * 22 * s
                _text(layer, a, (lx + 10 * s, y), 0.4 * s, AMBER)
                _text(layer, b, (lx + 10 * s, y + 11 * s), 0.34 * s, _c(WHITE, 0.7))

        # idle prompt
        if f is None:
            msg = "SHOW BOTH HANDS  -  THUMB + INDEX FINGERS  -  TO OPEN A FRAME" if hands else \
                  "NO HANDS DETECTED  -  RAISE BOTH HANDS INTO VIEW"
            a = 0.6 + 0.4 * math.sin(now * 3.0)
            (tw, _), _ = cv2.getTextSize(msg, FONT, 0.6 * s, 1)
            _dim(out, (W - tw) / 2 - 18 * s, H - 92 * s, (W + tw) / 2 + 18 * s, H - 56 * s, 0.5)
            _text(layer, msg, ((W - tw) / 2, H - 68 * s), 0.6 * s, _c(CYAN, a))

        _text(layer, "ANY KEY hide/show UI   Q / ESC quit   Shift+F fullscreen   Shift+S snapshot   Shift+D debug hands",
              (14 * s, H - 12 * s), 0.38 * s, _c(GREY, 0.9))

    def _toast(self, layer, ctrl: Controller, now, s):
        text, kind, t0 = ctrl.toast
        age = now - t0
        if age < 0 or age > 2.0 or not text:
            return
        a = 1.0 if age < 1.4 else max(0.0, (2.0 - age) / 0.6)
        col = {"fx": MAGENTA, "freeze": ICE, "warn": AMBER}.get(kind, CYAN)
        H, W = layer.shape[:2]
        msg = "[ %s ]" % text
        (tw, _), _ = cv2.getTextSize(msg, FONT_B, 0.9 * s, 2)
        _text(layer, msg, ((W - tw) / 2, H - 120 * s), 0.9 * s, _c(col, a), 2, FONT_B)
