"""Gesture state machine: acquire / track / lock / re-engage / switch FX / freeze / dismiss."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import VirtualFrame, polygon_from_hands
from .hands import FIST, FRAME, PALM, PEACE, THREE, Hand

ACQUIRE_HOLD = 0.35     # s both hands must hold the frame pose to create a frame
REENGAGE_HOLD = 0.12    # s to grab an existing, paused frame again
FX_REPEAT = 1.10        # s between repeated FX switches while a gesture is held
FREEZE_HOLD = 1.00      # s open 5-finger palm must be held to pin/unpin frame position
DISMISS_HOLD = 1.00     # s fist must be held to dismiss
COMMAND_COOLDOWN = 0.40  # s dead time after any command
TWIST_FIST_GRACE = 0.28  # s a fist must hold before interrupting 2-hand tracking (prevents edge-on twist drops)


@dataclass
class Ring:
    pos: Tuple[float, float]
    frac: float
    text: str
    kind: str  # 'acquire' | 'freeze' | 'dismiss'


@dataclass
class UIInfo:
    preview: Optional[np.ndarray] = None       # quad of the frame about to be created
    preview_frac: float = 0.0
    rings: List[Ring] = field(default_factory=list)


@dataclass
class _Cmd:
    label: str
    since: float
    fired_at: Optional[float] = None


class Controller:
    def __init__(self, effect_names: List[str]):
        self.effect_names = effect_names
        self.frame: Optional[VirtualFrame] = None
        self.effect_idx = 0
        self.toast: Tuple[str, str, float] = ("", "info", -10.0)
        self._grab_since: Optional[float] = None
        self._cmds: Dict[int, _Cmd] = {}
        self._block_until = 0.0
        self._last_now = 0.0

    # ----------------------------------------------------------------- public actions
    def say(self, text: str, kind: str = "info", now: Optional[float] = None):
        self.toast = (text, kind, self._last_now if now is None else now)

    def select_effect(self, idx: int, now: Optional[float] = None):
        n = len(self.effect_names)
        self.effect_idx = idx % n
        if self.frame is not None:
            self.frame.effect_idx = self.effect_idx
            self.frame.fx_changed = self._last_now if now is None else now
        self.say("FILTER > %s" % self.effect_names[self.effect_idx], "fx", now)

    def next_effect(self, now: Optional[float] = None):
        self.select_effect(self.effect_idx + 1, now)

    def prev_effect(self, now: Optional[float] = None):
        self.select_effect(self.effect_idx - 1, now)

    def toggle_freeze(self, now: Optional[float] = None):
        f = self.frame
        if f is None or f.dismissing:
            return
        f.frozen = not f.frozen
        if f.frozen:
            f.tracking = False
        self.say("FRAME FROZEN IN PLACE" if f.frozen else "FRAME UNFROZEN", "freeze", now)

    def dismiss(self, now: Optional[float] = None):
        f = self.frame
        if f is None or f.dismissing:
            return
        n = self._last_now if now is None else now
        f.dismiss(n)
        self.say("FRAME DISMISSED", "warn", n)

    def create_default(self, width: int, height: int, now: float):
        """Keyboard fallback: spawn a centred quad (useful without hands / for testing)."""
        cx, cy, w, h = width / 2, height / 2, width * 0.21, height * 0.22
        verts = np.array([[cx - w, cy - h], [cx + w, cy - h], [cx + w, cy + h], [cx - w, cy + h]])
        self.frame = VirtualFrame(verts, now, self.effect_idx)
        self.frame.tracking = False
        self.say("DEMO FRAME CREATED", "info", now)

    # ----------------------------------------------------------------- per-frame update
    @staticmethod
    def _order(pair: List[Hand], f: Optional[VirtualFrame]):
        """Hand A / hand B. Keeps each corner attached to the same hand even while twisting
        or crossing wrists (by track ID first, then by nearest previous side centroid)."""
        if f is not None and f.ids is not None:
            by = {h.id: h for h in pair}
            if f.ids[0] in by and f.ids[1] in by:
                return by[f.ids[0]], by[f.ids[1]]
            # Track ID changed (e.g. after a brief occlusion mid-twist): match to closest previous side
            prev_a = 0.5 * (f.verts[0] + f.verts[3])
            prev_b = 0.5 * (f.verts[1] + f.verts[2])
            h0, h1 = pair[0], pair[1]
            m0 = 0.5 * (h0.pts[8] + h0.pts[4])
            m1 = 0.5 * (h1.pts[8] + h1.pts[4])
            d_keep = np.linalg.norm(m0 - prev_a) + np.linalg.norm(m1 - prev_b)
            d_swap = np.linalg.norm(m1 - prev_a) + np.linalg.norm(m0 - prev_b)
            a, b = (h0, h1) if d_keep <= d_swap else (h1, h0)
            f.ids = (a.id, b.id)
            return a, b
        a, b = sorted(pair, key=lambda h: h.wrist[0])
        if f is not None:
            f.ids = (a.id, b.id)
        return a, b

    @staticmethod
    def _is_interrupting_cmd(h: Hand, now: float) -> bool:
        """True if `h` is clearly giving a command gesture rather than twisting/pinching the frame."""
        if h.label in (PEACE, THREE, PALM):
            return True
        if h.label == FIST and (now - h.label_since) >= TWIST_FIST_GRACE:
            return True
        return False

    def update(self, hands: List[Hand], now: float) -> UIInfo:
        dt = max(1e-3, min(0.1, now - self._last_now)) if self._last_now else 1 / 30
        self._last_now = now
        ui = UIInfo()
        f = self.frame

        if f is not None and f.dismissed(now):
            self.frame = f = None
            self._cmds.clear()

        fh = sorted((h for h in hands if h.label == FRAME), key=lambda h: -h.last_seen)[:2]
        active_pair: Optional[List[Hand]] = None
        if f is not None and f.frozen:
            # Frozen frame stays pinned in place (live real-time video continues inside) until unfrozen.
            pass
        elif f is not None and f.tracking and not f.dismissing:
            # Once tracking, keep following ANY 2 tracked hands continuously through twists,
            # pinches, and edge-on angles — never lock unless a hand leaves or gives a command.
            recent = sorted(hands, key=lambda h: -h.last_seen)[:2]
            if len(recent) == 2 and not any(self._is_interrupting_cmd(h, now) for h in recent):
                active_pair = recent
        elif len(fh) == 2 and (f is None or not f.dismissing):
            active_pair = fh

        if active_pair is not None:
            a, b = self._order(active_pair, f)
            verts = polygon_from_hands(a.pts, b.pts)
            merge = 0.45 * 0.5 * (a.palm_size + b.palm_size)
            centre = tuple(verts.mean(axis=0))
            if self._grab_since is None:
                self._grab_since = now
            held = now - self._grab_since
            if f is None:
                if held >= ACQUIRE_HOLD:
                    self.frame = f = VirtualFrame(verts, now, self.effect_idx)
                    f.ids = (a.id, b.id)
                    f.merge_dist = merge
                    self.say("FRAME ACQUIRED", "info", now)
                else:
                    ui.preview = verts
                    ui.preview_frac = held / ACQUIRE_HOLD
                    ui.rings.append(Ring(centre, ui.preview_frac, "ACQUIRING FRAME", "acquire"))
            elif f.tracking:
                f.merge_dist = merge
                f.update_target(verts, now, dt)
            elif held >= REENGAGE_HOLD:
                f.begin_tracking(now)
                f.merge_dist = merge
                f.update_target(verts, now, dt)
                self.say("FRAME ENGAGED", "info", now)
            else:
                ui.preview = verts
                ui.preview_frac = held / REENGAGE_HOLD
        else:
            self._grab_since = None
            if f is not None and f.tracking:
                f.tracking = False

        if active_pair is None and (f is None or not f.dismissing):
            self._commands(hands, ui, now)
        return ui

    # ----------------------------------------------------------------- command gestures
    def _commands(self, hands: List[Hand], ui: UIInfo, now: float):
        seen = set()
        for h in hands:
            if not h.visible or h.label not in (PEACE, THREE, PALM, FIST):
                continue
            seen.add(h.id)
            rec = self._cmds.get(h.id)
            if rec is None or rec.label != h.label or rec.since != h.label_since:
                rec = self._cmds[h.id] = _Cmd(h.label, h.label_since)
            held = now - h.label_since
            anchor = (float(h.wrist[0]), float(h.wrist[1]))

            if h.label in (PEACE, THREE):
                if now >= self._block_until and (rec.fired_at is None or now - rec.fired_at >= FX_REPEAT):
                    rec.fired_at = now
                    self._block_until = now + COMMAND_COOLDOWN
                    (self.next_effect if h.label == PEACE else self.prev_effect)(now)
            elif self.frame is not None and h.label == PALM and rec.fired_at is None:
                ui.rings.append(Ring(anchor, min(1.0, held / FREEZE_HOLD),
                                     "HOLD: UNFREEZE" if self.frame.frozen else "HOLD: FREEZE", "freeze"))
                if held >= FREEZE_HOLD and now >= self._block_until:
                    rec.fired_at = now
                    self._block_until = now + COMMAND_COOLDOWN
                    self.toggle_freeze(now)
            elif self.frame is not None and h.label == FIST and rec.fired_at is None:
                ui.rings.append(Ring(anchor, min(1.0, held / DISMISS_HOLD), "HOLD: DISMISS", "dismiss"))
                if held >= DISMISS_HOLD:
                    rec.fired_at = now
                    self.dismiss(now)
        for hid in list(self._cmds):
            if hid not in seen:
                del self._cmds[hid]
