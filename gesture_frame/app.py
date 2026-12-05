"""Main application loop: camera -> hand tracking -> gesture controller -> composite -> HUD."""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

from .controller import Controller
from .effects import build_effects
from .hands import HandTracker
from .render import Hud, composite_effect

WINDOW = "GESTURE//FRAME - AR VISION CORE"
DETECT_WIDTH = 640  # frames are downscaled to this width for the hand landmarker


class Camera:
    """Webcam reader on a background thread (always serves the newest frame -> low latency),
    or a plain sequential reader for video files."""

    def __init__(self, source, width: int, height: int):
        self.is_file = isinstance(source, str)
        if self.is_file:
            self.cap = cv2.VideoCapture(source)
        else:
            self.cap = None
            try:
                self.cap = cv2.VideoCapture(int(source), cv2.CAP_AVFOUNDATION)
            except Exception:
                pass
            if self.cap is None or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(source))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not open the video source. On macOS, allow camera access for your terminal in "
                "System Settings > Privacy & Security > Camera, then retry (try --camera 1 if needed).")
        self._fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._seen = 0
        self._stop = False
        self._next_t = time.perf_counter()
        if not self.is_file:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        if self.is_file:
            self._next_t += 1.0 / max(1.0, self._fps)
            delay = self._next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._next_t = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:  # loop the clip
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            return frame if ok else None
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._seen, timeout):
                return None
            self._seen = self._seq
            return self._frame

    def release(self):
        self._stop = True
        if not self.is_file:
            self._thread.join(timeout=1.0)
        self.cap.release()


def run(args) -> int:
    effects = build_effects()
    names = [e.name for e in effects]
    ctrl = Controller(names)
    hud = Hud(names)
    tracker = HandTracker(args.model)
    cam = Camera(args.video if args.video else args.camera, args.width, args.height)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    fullscreen = False
    if args.fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        fullscreen = True

    stats = {"fps": 0.0, "ms": 0.0}
    last = time.perf_counter()
    t0 = last
    snap_dir = os.path.join(os.path.dirname(os.path.abspath(args.model)), "captures")
    print("Running. Press ANY KEY to hide/show UI | Q/ESC quit | "
          "Shift+F fullscreen | Shift+S snapshot | Shift+D debug hands | Shift+C demo frame")

    try:
        while True:
            frame = cam.read()
            if frame is None:
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
                continue
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]
            now = time.perf_counter()
            tproc = now

            small = frame if W <= DETECT_WIDTH else cv2.resize(
                frame, (DETECT_WIDTH, int(round(DETECT_WIDTH * H / W))), interpolation=cv2.INTER_AREA)
            hands = tracker.update(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), W, H, now)
            ui = ctrl.update(hands, now)

            out = frame.copy()
            f = ctrl.frame
            if f is not None:
                flash = max(0.0, 1.0 - (now - f.fx_changed) / 0.3)
                composite_effect(frame, out, f.display_poly(now), effects[f.effect_idx], now - t0, f,
                                 flash=flash, max_side=args.max_patch)
            hud.draw(out, ctrl, ui, hands, stats, now)

            done = time.perf_counter()
            stats["ms"] += ((done - tproc) * 1000.0 - stats["ms"]) * 0.1
            dt = done - last
            last = done
            if dt > 0:
                stats["fps"] += (1.0 / dt - stats["fps"]) * 0.1

            cv2.imshow(WINDOW, out)
            raw_key = cv2.waitKey(1)
            if raw_key != -1:
                key = raw_key & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("F"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                elif key == ord("D"):
                    hud.debug = not hud.debug
                elif key == ord("C"):
                    ctrl.create_default(W, H, now)
                elif key == ord("S"):
                    os.makedirs(snap_dir, exist_ok=True)
                    path = os.path.join(snap_dir, time.strftime("snap_%Y%m%d_%H%M%S.png"))
                    cv2.imwrite(path, out)
                    ctrl.say("SNAPSHOT SAVED", "info", now)
                    print("saved", path)
                else:
                    hud.show = not hud.show
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0
