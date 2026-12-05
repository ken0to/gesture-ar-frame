"""Offline self-tests (no camera needed):  python main.py --selftest

 1. every effect runs on an 800x450 ROI and extreme sizes, returns right shape/dtype
 2. effects touch ONLY the pixels inside quads, skewed shapes, triangles, and twisted bow-ties
 3. polygon geometry: 4-corner quad, 3-corner pinch merge, bow-tie crossing detection
 4. finger-state / gesture classification (open frame, pinched frame, commands, rotation-invariant)
 5. gesture state machine: acquire, move, resize, pinch->triangle, twist->bow-tie, lock, FX, freeze, dismiss
 6. responsiveness, jitter, flicker robustness, clean hands (no dots by default)
 7. renders contact sheet + quad / triangle / bow-tie HUD screenshots into tests/out/
"""

from __future__ import annotations

import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gesture_frame.controller import Controller  # noqa: E402
from gesture_frame.effects import build_effects  # noqa: E402
from gesture_frame.geometry import (  # noqa: E402
    is_twisted,
    polygon_from_hands,
    reduced_polygon,
    twist_intersection,
)
from gesture_frame.hands import FIST, FRAME, OTHER, PALM, PEACE, THREE, HandTracker  # noqa: E402
from gesture_frame.render import Hud, composite_effect  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
W, H = 1280, 720
_failures = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        _failures.append(msg)


# ------------------------------------------------------------------ synthetic data
def make_scene(w=W, h=H, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([40 + 90 * xx / w, 60 + 80 * yy / h, 110 + 60 * (1 - xx / w)], axis=2).astype(np.uint8)
    for _ in range(14):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(img, c, int(rng.integers(30, 130)), tuple(int(v) for v in rng.integers(30, 255, 3)), -1, cv2.LINE_AA)
    cv2.ellipse(img, (w // 2, h // 2), (150, 190), 0, 0, 360, (150, 175, 225), -1, cv2.LINE_AA)  # "face"
    cv2.circle(img, (w // 2 - 55, h // 2 - 40), 18, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.circle(img, (w // 2 + 55, h // 2 - 40), 18, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.ellipse(img, (w // 2, h // 2 + 55), (65, 35), 0, 10, 170, (40, 40, 160), 6, cv2.LINE_AA)
    cv2.putText(img, "GESTURE FRAME", (w // 2 - 230, h - 90), cv2.FONT_HERSHEY_DUPLEX, 1.8, (240, 240, 240), 3, cv2.LINE_AA)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


_MCP = {1: (-30, -100), 2: (0, -105), 3: (28, -98), 4: (55, -85)}
_LEAN = {1: -0.10, 2: 0.0, 3: 0.08, 4: 0.20}
_LEN = {1: (45, 28, 22), 2: (50, 30, 24), 3: (45, 28, 22), 4: (35, 22, 20)}


def make_hand(web_at, rot_deg, pose, scale=1.0, thumb_dir=(-0.35, 1.0), mirror=False, pinch=False):
    """Synthetic 21-landmark hand.
    Default C-pose has index finger pointing UP and thumb pointing DOWN (matching webcam pose).
    Set `pinch=True` to bring thumb tip and index tip together (for a 3-corner triangle)."""
    p = np.zeros((21, 2))
    p[1], p[2] = (-20, -25), (-40, -50)
    if "T" in pose:
        d = np.array(thumb_dir, float)
        d /= np.linalg.norm(d)
        p[3] = p[2] + d * 42
        p[4] = p[3] + d * 42
    else:
        p[3], p[4] = p[2] + np.array([18, -8]), p[2] + np.array([28, -6])
    for fi, key in zip((1, 2, 3, 4), "IMRP"):
        mcp = np.array(_MCP[fi], float)
        d = np.array([_LEAN[fi], -1.0])
        d /= np.linalg.norm(d)
        l1, l2, l3 = _LEN[fi]
        base = 1 + 4 * fi
        p[base] = mcp
        if key in pose:
            p[base + 1] = mcp + d * l1
            p[base + 2] = p[base + 1] + d * l2
            p[base + 3] = p[base + 2] + d * l3
        else:
            p[base + 1] = mcp + d * l1 * 0.9
            p[base + 2] = p[base + 1] - d * l2 * 0.9
            p[base + 3] = p[base + 2] - d * l3 * 0.7
    if pinch:
        # bring index tip and thumb tip together in front of the hand
        meet = np.array([-45.0, -145.0])
        p[6] = p[5] + np.array([-8.0, -32.0])
        p[7] = 0.5 * (p[6] + meet)
        p[8] = meet + np.array([2.0, -2.0])
        p[3] = 0.5 * (p[2] + meet)
        p[4] = meet + np.array([-2.0, 2.0])
    web = 0.5 * (p[2] + p[5])
    if mirror:
        p[:, 0] = 2 * web[0] - p[:, 0]
    a = math.radians(rot_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return ((p - web) * scale) @ R.T + np.array(web_at, float)


FRAME_POSE = {"T", "I"}


def hand_pair(cx=640.0, cy=380.0, sep=270.0, rot_l=0.0, rot_r=0.0, pose=FRAME_POSE,
              pinch_l=False, pinch_r=False, dy_l=0.0, dy_r=0.0):
    """Left hand (index up, thumb down) + right hand (index up, thumb down).
    Twist one hand (e.g. rot_r=180) -> thumb goes on top, index on bottom -> bow-tie!"""
    left = make_hand((cx - sep, cy + dy_l), rot_l, pose, mirror=True, pinch=pinch_l)
    right = make_hand((cx + sep, cy + dy_r), rot_r, pose, mirror=False, pinch=pinch_r)
    return [left, right]


def new_tracker():
    tr = HandTracker.__new__(HandTracker)
    tr._tracks, tr._next_id, tr._last_ts = [], 0, 0
    return tr


# ------------------------------------------------------------------ tests
def test_effects():
    print("[1] effects on an 800x450 ROI")
    effs = build_effects()
    scene = cv2.resize(make_scene(), (800, 450))
    check(len(effs) == 12, "12 effects registered")
    for e in effs:
        for k in range(2):
            out = e.apply(scene, 1.0 + k * 0.1)
        n = 12
        t0 = time.perf_counter()
        for k in range(n):
            out = e.apply(scene, 2.0 + k * 0.03)
        ms = (time.perf_counter() - t0) / n * 1000
        ok = out.shape == scene.shape and out.dtype == np.uint8
        diff = float(np.abs(out.astype(int) - scene.astype(int)).mean())
        check(ok and diff > 1.0, "%-22s shape/dtype ok, differs from source (%.1f), %5.1f ms" % (e.name, diff, ms))
    for sz in [(64, 48), (33, 200), (200, 33), (1600, 900)]:
        s = cv2.resize(scene, sz)
        good = True
        for e in effs:
            try:
                o = e.apply(s, 0.5)
                good &= o.shape == s.shape and o.dtype == np.uint8
            except Exception as ex:  # noqa: BLE001
                print("     exception", e.name, sz, repr(ex))
                good = False
        check(good, "all effects robust at ROI size %s" % (sz,))


def test_composite():
    print("[2] effects only change pixels inside quads, triangles, and twisted bow-ties")
    scene = make_scene()
    effs = build_effects()
    shapes = {
        "trapezoid": np.array([[360, 210], [890, 170], [950, 520], [310, 460]], float),
        "triangle": np.array([[340, 360], [920, 180], [880, 540]], float),
        "bow-tie": np.array([[320, 200], [940, 520], [940, 200], [320, 520]], float),
    }
    for name, poly in shapes.items():
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
        grown = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        bad_out, empty_in = 0, 0
        for e in effs:
            out = scene.copy()
            composite_effect(scene, out, poly, e, 1.5)
            outside = grown == 0
            bad_out += int((out[outside] != scene[outside]).any())
            inside = mask > 0
            empty_in += int(np.abs(out[inside].astype(int) - scene[inside].astype(int)).mean() < 1.0)
        check(bad_out == 0 and empty_in == 0, "%-10s: 12/12 effects strictly inside & active" % name)

    # Specifically confirm BOTH lobes of the bow-tie are modified
    bow = shapes["bow-tie"]
    out = scene.copy()
    composite_effect(scene, out, bow, effs[2], 1.0)  # Negative
    left_lobe_changed = (out[360, 400] != scene[360, 400]).any()
    right_lobe_changed = (out[360, 860] != scene[360, 860]).any()
    top_gap_untouched = (out[210, 630] == scene[210, 630]).all()
    check(left_lobe_changed and right_lobe_changed and top_gap_untouched,
          "bow-tie fills both lobes and leaves the open V-gaps untouched")

    off = np.array([[-80, -40], [300, 50], [280, 320], [-60, 260]], float)
    out = scene.copy()
    composite_effect(scene, out, off, effs[0], 1.0)
    check(True, "polygon partially outside the frame renders without error")


def test_geometry():
    print("[3] polygon geometry (quad, 3-corner pinch, twisted bow-tie)")
    quad = np.array([[300, 200], [900, 220], [880, 500], [320, 480]], float)
    check(len(reduced_polygon(quad, 30)) == 4 and not is_twisted(quad), "normal 4-pt quad is not twisted")

    pinched = np.array([[310, 350], [900, 200], [900, 500], [320, 360]], float)
    tri = reduced_polygon(pinched, 30)
    check(len(tri) == 3 and not is_twisted(tri), "pinched corner merges smoothly to 3-pt triangle")

    bowtie = np.array([[300, 200], [900, 500], [900, 200], [300, 500]], float)
    hit = twist_intersection(bowtie)
    check(is_twisted(bowtie) and hit is not None and np.allclose(hit, [600, 350], atol=1.0),
          "bow-tie crossing detected at exact centre (%.0f, %.0f)" % (hit[0], hit[1]))


def test_classification():
    print("[4] gesture classification (rotation-invariant + pinch)")
    tr = new_tracker()
    cases = {
        FRAME: {"T", "I"}, PEACE: {"I", "M"}, THREE: {"I", "M", "R"},
        PALM: {"I", "M", "R", "P", "T"}, FIST: set(),
    }
    for rot in (0, 40, 90, 180, 270):
        res = {}
        for lab, pose in cases.items():
            tr._tracks = []
            h = tr.associate([make_hand((600, 400), rot, pose)], W, H, 0.0)[0]
            res[lab] = h.raw_label
        check(all(res[k] == k for k in cases), "rot %3d: %s" % (rot, res))
    tr._tracks = []
    h = tr.associate([make_hand((600, 400), 0, FRAME_POSE, pinch=True)], W, H, 0.0)[0]
    check(h.raw_label == FRAME, "pinched hand still counts as FRAME (for 3-corner triangle)")
    tr._tracks = []
    h = tr.associate([make_hand((600, 400), 0, {"I"})], W, H, 0.0)[0]
    check(h.raw_label == OTHER, "pointing finger alone is not a command")


def run_hands(ctrl, tr, seq, t, dt=1 / 30):
    ui = None
    for dur, fn in seq:
        t_end = t + dur
        t_start = t
        while t < t_end:
            hands = tr.associate(fn(t - t_start), W, H, t)
            ui = ctrl.update(hands, t)
            t += dt
    return t, ui


def test_state_machine():
    print("[5] gesture state machine (quad -> stretch -> triangle -> bow-tie -> commands)")
    effs = build_effects()
    ctrl = Controller([e.name for e in effs])
    tr = new_tracker()
    t = 100.0

    t, _ = run_hands(ctrl, tr, [(0.6, lambda s: [])], t)
    check(ctrl.frame is None, "no hands -> no frame")

    # Peace sign / 3 fingers must switch filters even in STANDBY (before any frame is opened)
    def one(pose, x=300):
        return lambda s: [make_hand((x, 400), 0, pose)]

    t, _ = run_hands(ctrl, tr, [(0.45, one({"I", "M"}))], t)
    check(ctrl.effect_idx == 1, "peace sign in STANDBY -> next filter (idx %d)" % ctrl.effect_idx)
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)
    t, _ = run_hands(ctrl, tr, [(0.45, one({"I", "M", "R"}))], t)
    check(ctrl.effect_idx == 0, "three fingers in STANDBY -> prev filter (idx %d)" % ctrl.effect_idx)
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)

    t, _ = run_hands(ctrl, tr, [(0.25, lambda s: hand_pair())], t)
    check(ctrl.frame is None, "frame not created before hold time (debounce)")
    t, _ = run_hands(ctrl, tr, [(0.9, lambda s: hand_pair())], t)
    f = ctrl.frame
    check(f is not None and f.tracking and len(f.corners()) == 4 and not is_twisted(f.corners()),
          "4-corner quad acquired after holding pose")

    c0 = f.centroid.copy()
    t, _ = run_hands(ctrl, tr, [(1.1, lambda s: hand_pair(cx=640 + 120 * min(1, s)))], t)
    check(abs(ctrl.frame.centroid[0] - (c0[0] + 120)) < 10, "moves smoothly with the hands")

    # Pinch left hand -> 3-corner triangle
    t, _ = run_hands(ctrl, tr, [(0.6, lambda s: hand_pair(cx=760, pinch_l=True))], t)
    check(ctrl.frame.tracking and len(ctrl.frame.corners()) == 3,
          "pinching one hand turns frame into 3-corner triangle")

    # Open back up and twist right hand 180 deg, simulating edge-on OTHER pose mid-twist -> NEVER locks!
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: hand_pair(cx=640))], t)
    locked_during_twist = False
    for step in range(36):
        frac = min(1.0, step / 27.0)
        rot = 180.0 * frac
        # Mid-twist (60..120 deg) right hand looks edge-on (index-only -> OTHER)
        r_pose = {"I"} if 55.0 <= rot <= 125.0 else FRAME_POSE
        left = make_hand((640 - 270, 380), 0.0, FRAME_POSE, mirror=True)
        right = make_hand((640 + 270, 380), rot, r_pose, mirror=False)
        ctrl.update(tr.associate([left, right], W, H, t), t)
        if not ctrl.frame.tracking:
            locked_during_twist = True
        t += 1 / 30
    poly_bt = ctrl.frame.corners()
    check(not locked_during_twist and ctrl.frame.tracking and len(poly_bt) == 4 and is_twisted(poly_bt),
          "twisting one hand (even edge-on mid-twist) bends into bow-tie without ever locking")

    # Untwist then drop hands -> pauses in place for single-hand commands
    t, _ = run_hands(ctrl, tr, [(0.6, lambda s: hand_pair(cx=640, rot_r=0.0))], t)
    locked = ctrl.frame.verts.copy()
    t, _ = run_hands(ctrl, tr, [(0.6, lambda s: [])], t)
    check(ctrl.frame is not None and not ctrl.frame.tracking, "hands leave -> frame holds in place")
    check(np.allclose(ctrl.frame.verts, locked), "held frame does not drift")

    t, _ = run_hands(ctrl, tr, [(0.6, one({"I", "M"}))], t)
    check(ctrl.effect_idx == 1, "peace sign -> next filter (idx %d)" % ctrl.effect_idx)
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)
    t, _ = run_hands(ctrl, tr, [(0.6, one({"I", "M", "R"}))], t)
    check(ctrl.effect_idx == 0, "three fingers -> previous filter (idx %d)" % ctrl.effect_idx)
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)

    t, _ = run_hands(ctrl, tr, [(0.5, one({"I", "M", "R", "P", "T"}))], t)
    check(not ctrl.frame.frozen, "palm held briefly does not freeze")
    t, _ = run_hands(ctrl, tr, [(1.2, one({"I", "M", "R", "P", "T"}))], t)
    check(ctrl.frame.frozen, "palm held 1.0s -> FROZEN in place")
    frozen_verts = ctrl.frame.verts.copy()
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: hand_pair(cx=350, cy=250))], t)
    check(np.allclose(ctrl.frame.verts, frozen_verts), "frozen frame stays pinned even if hands move")
    # Confirm live real-time video still updates inside a frozen frame
    s1 = make_scene(seed=3)
    s2 = make_scene(seed=9)
    o1, o2 = s1.copy(), s2.copy()
    composite_effect(s1, o1, ctrl.frame.display_poly(t), effs[3], t, ctrl.frame)
    composite_effect(s2, o2, ctrl.frame.display_poly(t), effs[3], t, ctrl.frame)
    check(float(np.abs(o1.astype(int) - o2.astype(int)).mean()) > 5.0,
          "video inside frozen frame stays live real-time (no stale face snapshot)")
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)
    t, _ = run_hands(ctrl, tr, [(1.3, one({"I", "M", "R", "P", "T"}))], t)
    check(not ctrl.frame.frozen, "palm again -> UNFROZEN")
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)

    t, _ = run_hands(ctrl, tr, [(0.6, one(set()))], t)
    check(ctrl.frame is not None and not ctrl.frame.dismissing, "fist held briefly does not dismiss")
    t, _ = run_hands(ctrl, tr, [(0.9, one(set()))], t)
    check(ctrl.frame is not None and ctrl.frame.dismissing, "fist held 1s -> dismissing animation")
    t, _ = run_hands(ctrl, tr, [(0.8, lambda s: [])], t)
    check(ctrl.frame is None, "frame removed after the dismiss animation")

    # Re-acquire + re-engage
    t, _ = run_hands(ctrl, tr, [(1.2, lambda s: hand_pair())], t)
    check(ctrl.frame is not None, "new frame can be created again")
    t, _ = run_hands(ctrl, tr, [(0.5, lambda s: [])], t)
    t, _ = run_hands(ctrl, tr, [(1.2, lambda s: hand_pair(cx=500, cy=320))], t)
    check(ctrl.frame.tracking and abs(ctrl.frame.centroid[0] - 500) < 20, "re-forming pose re-engages locked frame")


def test_responsiveness_and_robustness():
    print("[6] responsiveness, jitter, flicker, and clean hands")
    effs = build_effects()
    ctrl = Controller([e.name for e in effs])
    tr = new_tracker()
    t = 5.0
    t, _ = run_hands(ctrl, tr, [(1.2, lambda s: hand_pair(cx=400))], t)

    errs = []
    t0 = t
    speed = 500.0
    for _ in range(60):
        cx_true = 400 + speed * (t - t0)
        pair = hand_pair(cx=cx_true)
        target_cx = float(polygon_from_hands(pair[0], pair[1])[:, 0].mean())
        ctrl.update(tr.associate(pair, W, H, t), t)
        errs.append(target_cx - float(ctrl.frame.centroid[0]))
        t += 1 / 30
    lag_ms = np.mean(errs[20:]) / speed * 1000
    check(lag_ms < 30, "steady-state lag at 500 px/s = %.1f ms (%.1f px)" % (lag_ms, np.mean(errs[20:])))

    # Jitter test
    rng = np.random.default_rng(1)
    noisy = lambda s: [h + rng.normal(0, 1.5, h.shape) for h in hand_pair()]  # noqa: E731
    t, _ = run_hands(ctrl, tr, [(1.0, noisy)], t)
    log = []
    for _ in range(90):
        ctrl.update(tr.associate(noisy(0), W, H, t), t)
        log.append(ctrl.frame.centroid.copy())
        t += 1 / 30
    log = np.array(log)
    check(log.std(axis=0).max() < 0.7, "static hands + 1.5px noise: centroid std %.2f px" % log.std(axis=0).max())

    # Single-frame flicker + short dropout
    flick = 0
    for i in range(45):
        pose = {"T", "I", "M", "R", "P"} if i % 6 == 0 else FRAME_POSE
        ctrl.update(tr.associate(hand_pair(pose=pose), W, H, t), t)
        flick += int(not ctrl.frame.tracking)
        t += 1 / 30
    check(flick == 0, "single-frame misclassifications never unlock the frame")

    t, _ = run_hands(ctrl, tr, [(0.1, lambda s: [])], t)
    check(ctrl.frame.tracking, "short tracking dropout does not unlock the frame")

    # Clean hands check: with no active frame and hud.show=False, hands leave image untouched
    hud = Hud([e.name for e in effs])
    hud.show = False
    empty_ctrl = Controller([e.name for e in effs])
    hands = tr.associate(hand_pair(), W, H, t)
    ui = empty_ctrl.update([], t)
    blank = np.zeros((H, W, 3), np.uint8)
    hud.draw(blank, empty_ctrl, ui, hands, {"fps": 30.0, "ms": 10.0}, t)
    check(int(blank.max()) == 0, "clean hands: zero dots/skeleton drawn by default")


def test_visuals():
    print("[7] rendering contact sheet + quad / triangle / bow-tie HUD screenshots -> %s" % OUT)
    os.makedirs(OUT, exist_ok=True)
    scene = make_scene()
    effs = build_effects()
    tiles = []
    poly_tile = np.array([[300, 180], [980, 140], [950, 560], [330, 520]], float)
    for i, e in enumerate(effs):
        out = scene.copy()
        for k in range(3):
            composite_effect(scene, out, poly_tile, e, 3.0 + k * 0.05)
        cv2.polylines(out, [poly_tile.astype(np.int32)], True, (255, 225, 40), 2, cv2.LINE_AA)
        cv2.putText(out, "%02d %s" % (i + 1, e.name), (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(out, (640, 360)))
    rows = [np.hstack(tiles[r * 3:(r + 1) * 3]) for r in range(4)]
    cv2.imwrite(os.path.join(OUT, "contact_sheet.png"), np.vstack(rows))

    hud = Hud([e.name for e in effs])

    # 1) Twisted bow-tie with Pixelation (matching user reference!)
    ctrl = Controller([e.name for e in effs])
    tr = new_tracker()
    t = 50.0
    t, _ = run_hands(ctrl, tr, [(0.8, lambda s: hand_pair(cx=640, cy=380, sep=280))], t)
    t, _ = run_hands(ctrl, tr, [(1.0, lambda s: hand_pair(cx=640, cy=380, sep=280, rot_r=180.0))], t)
    hands = tr.associate(hand_pair(cx=640, cy=380, sep=280, rot_r=180.0), W, H, t)
    ui = ctrl.update(hands, t)
    out = scene.copy()
    composite_effect(scene, out, ctrl.frame.display_poly(t), effs[0], t, ctrl.frame)
    hud.draw(out, ctrl, ui, hands, {"fps": 30.0, "ms": 11.4}, t)
    cv2.imwrite(os.path.join(OUT, "hud_bowtie.png"), out)

    # 2) 3-corner triangle with Cyber Hologram
    ctrl2 = Controller([e.name for e in effs])
    tr2 = new_tracker()
    t = 70.0
    t, _ = run_hands(ctrl2, tr2, [(0.9, lambda s: hand_pair(cx=640, cy=390, sep=280, pinch_l=True))], t)
    ctrl2.select_effect(7, t)
    hands = tr2.associate(hand_pair(cx=640, cy=390, sep=280, pinch_l=True), W, H, t)
    ui = ctrl2.update(hands, t)
    out = scene.copy()
    composite_effect(scene, out, ctrl2.frame.display_poly(t), effs[7], t, ctrl2.frame)
    hud.draw(out, ctrl2, ui, hands, {"fps": 30.0, "ms": 12.1}, t)
    cv2.imwrite(os.path.join(OUT, "hud_triangle.png"), out)

    check(True, "wrote contact_sheet.png, hud_bowtie.png, hud_triangle.png")


def run_all():
    for fn in (test_effects, test_composite, test_geometry, test_classification,
               test_state_machine, test_responsiveness_and_robustness, test_visuals):
        fn()
    print("\n%s (%d failures)" % ("ALL TESTS PASSED" if not _failures else "SOME TESTS FAILED", len(_failures)))
    for m in _failures:
        print("  -", m)
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(run_all())
