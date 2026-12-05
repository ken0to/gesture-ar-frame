"""The 12 real-time filters. Every effect receives an *upright* BGR patch (the rectangle's
content, warped so its own axes are horizontal/vertical) and returns a patch of the same size.
Because effects run in the rectangle's local space, grids, glyphs and rain rotate with it."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np

_RNG = np.random.default_rng()


class _Ref:
    """Screen-space reference: effects size their cells from the FRAME, not from the (changing)
    region they are applied to, so grids/glyphs stay put while the shape moves and bends."""
    w = 1280.0
    h = 720.0


REF = _Ref()


def set_reference(w: float, h: float):
    REF.w, REF.h = float(w), float(h)


def _u() -> float:
    return max(0.4, REF.h / 720.0)


def _nearest(value: float, options) -> int:
    return int(min(options, key=lambda o: abs(o - value)))


def _scale(h: int = 0) -> float:
    return float(np.clip(_u(), 0.5, 2.0))


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _clip8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- glyph atlas
_ATLAS: Dict[Tuple[str, int, int, bool], np.ndarray] = {}
_RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"


def glyph_atlas(chars: str, cw: int, ch: int, sort_by_density: bool) -> np.ndarray:
    """(n, ch, cw) uint8 glyph bitmaps rendered with Hershey fonts; optionally sorted dark->bright."""
    key = (chars, cw, ch, sort_by_density)
    if key in _ATLAS:
        return _ATLAS[key]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize("H", font, 1.0, 1)
    scale = min(cw * 0.88 / tw, ch * 0.70 / th)
    atlas = np.zeros((len(chars), ch, cw), np.uint8)
    for i, c in enumerate(chars):
        if c == " ":
            continue
        (gw, gh), _ = cv2.getTextSize(c, font, scale, 1)
        cell = np.zeros((ch, cw), np.uint8)
        cv2.putText(cell, c, (max(0, (cw - gw) // 2), (ch + gh) // 2), font, scale, 255, 1, cv2.LINE_AA)
        atlas[i] = cell
    if sort_by_density:
        dens = atlas.reshape(len(chars), -1).mean(axis=1)
        atlas = atlas[np.argsort(dens)]
        if atlas.max() > 0:  # densest glyph -> full brightness
            atlas = _clip8(atlas.astype(np.float32) * (255.0 / atlas.max()))
    _ATLAS[key] = atlas
    return atlas


class Effect:
    name = "EFFECT"
    short = "FX"
    origin = (0, 0)   # top-left of the processed region in frame coordinates (set by the renderer)
    mask = None       # uint8 polygon mask at the processed region's resolution (set by the renderer)

    def apply(self, img: np.ndarray, t: float) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- 1. pixelation
class Pixelate(Effect):
    name, short = "PIXELATION", "PIXEL"

    def apply(self, img, t):
        h, w = img.shape[:2]
        b = _nearest(16 * _u(), (8, 12, 16, 24))  # fixed on-screen block size
        sw, sh = max(1, w // b), max(1, h // b)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small = (small // 32) * 32 + 16  # posterise for a retro palette
        out = cv2.resize(small, (sw * b, sh * b), interpolation=cv2.INTER_NEAREST)
        out[::b, :] = (out[::b, :] * 0.78).astype(np.uint8)  # faint pixel grid
        out[:, ::b] = (out[:, ::b] * 0.78).astype(np.uint8)
        return cv2.copyMakeBorder(out, 0, h - sh * b, 0, w - sw * b, cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------- 2. edge detection
class Edges(Effect):
    name, short = "EDGE DETECTION", "EDGES"

    def apply(self, img, t):
        h, w = img.shape[:2]
        g = cv2.GaussianBlur(_gray(img), (5, 5), 0)
        med = float(np.median(g))
        lo = float(np.clip(0.5 * med, 20, 80))
        e = cv2.Canny(g, lo, lo * 2.6)
        e = cv2.dilate(e, np.ones((2, 2), np.uint8))
        glow = cv2.GaussianBlur(e, (0, 0), max(2.0, 4.0 * _u())).astype(np.float32) / 255.0
        m = (e.astype(np.float32) / 255.0)[..., None]
        neon = np.array([255, 235, 70], np.float32)  # BGR neon cyan
        out = img.astype(np.float32) * 0.07 + m * neon + glow[..., None] * neon * 0.55
        return _clip8(out)


# --------------------------------------------------------------------------- 3. negative
class Negative(Effect):
    name, short = "NEGATIVE", "NEG"

    def apply(self, img, t):
        return cv2.bitwise_not(img)


# --------------------------------------------------------------------------- 4. grayscale
class Grayscale(Effect):
    name, short = "GRAYSCALE", "GRAY"

    def apply(self, img, t):
        g = cv2.convertScaleAbs(_gray(img), alpha=1.08, beta=-6)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- 5. thermal vision
class Thermal(Effect):
    name, short = "THERMAL VISION", "THERMAL"

    def __init__(self):
        self._lo, self._hi = 40.0, 200.0
        self._spot = None

    def _m(self):
        return self.mask if (self.mask is not None and self.mask.any()) else None

    def apply(self, img, t):
        h, w = img.shape[:2]
        sc = _scale(h)
        heat = cv2.addWeighted(_gray(img), 0.5, img[..., 2], 0.5, 0)  # skin/warm tones read as hot
        heat = cv2.GaussianBlur(heat, (0, 0), max(1.5, 3.0 * _u()))
        lo, hi, _, _ = cv2.minMaxLoc(heat, self._m())
        self._lo += (lo - self._lo) * 0.08
        self._hi += (hi - self._hi) * 0.08
        span = max(40.0, self._hi - self._lo)
        hn = _clip8((heat.astype(np.float32) - self._lo) * (255.0 / span))
        cm = cv2.applyColorMap(hn, cv2.COLORMAP_INFERNO)
        cm = cv2.addWeighted(cm, 1.0, cv2.GaussianBlur(cm, (0, 0), max(3.0, 10.0 * _u())), 0.35, 0)

        # hottest point *inside the shape* (smoothed, on a downscaled map to avoid jitter)
        hs = hn if self._m() is None else cv2.bitwise_and(hn, self.mask)
        small = cv2.GaussianBlur(cv2.resize(hs, (max(8, w // 8), max(8, h // 8))), (0, 0), 2)
        _, mx, _, loc = cv2.minMaxLoc(small)
        spot = np.array([loc[0] * 8 + 4.0, loc[1] * 8 + 4.0])
        self._spot = spot if self._spot is None else self._spot + (spot - self._spot) * 0.25
        sx, sy = int(self._spot[0]), int(self._spot[1])
        r = int(13 * sc)
        cv2.circle(cm, (sx, sy), r, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(cm, (sx - r - 6, sy), (sx - r // 2, sy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(cm, (sx + r // 2, sy), (sx + r + 6, sy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(cm, (sx, sy - r - 6), (sx, sy - r // 2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(cm, (sx, sy + r // 2), (sx, sy + r + 6), (255, 255, 255), 1, cv2.LINE_AA)
        temp = 22.0 + (mx / 255.0) * 16.0
        cv2.putText(cm, "%.1fC" % temp, (max(2, min(w - 70, sx + r + 8)), max(14, sy - r)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, (255, 255, 255), 1, cv2.LINE_AA)
        return cm


# --------------------------------------------------------------------------- 6. night vision
class NightVision(Effect):
    name, short = "NIGHT VISION", "NIGHT"

    def __init__(self):
        self._gain = 1.5
        self._vig: Dict[Tuple[int, int], np.ndarray] = {}

    def _vignette(self, w, h):
        key = (w, h)
        if key not in self._vig:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            self._vig[key] = np.clip(1.15 - 0.62 * r2, 0.12, 1.0).astype(np.float32)
        return self._vig[key]

    def apply(self, img, t):
        h, w = img.shape[:2]
        sc = _scale(h)
        gray = _gray(img)
        mean = max(8.0, float(gray.mean()))
        self._gain += (float(np.clip(105.0 / mean, 0.7, 3.0)) - self._gain) * 0.1  # auto-gain
        g = cv2.convertScaleAbs(gray, alpha=self._gain)
        g = (255.0 * np.power(g.astype(np.float32) / 255.0, 0.75))
        noise = _RNG.normal(0, 20, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
        g += cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        g += 0.45 * cv2.GaussianBlur(g, (0, 0), max(2.0, 8.0 * _u()))  # phosphor bloom
        ys = np.arange(h, dtype=np.float32) + self.origin[1]
        g *= (0.90 + 0.10 * np.sin(ys * (2 * math.pi / max(3.0, 3.0 * sc))))[:, None]
        g *= self._vignette(w, h) * (0.95 + 0.05 * math.sin(t * 37.0))
        g = np.clip(g, 0, 255)
        out = _clip8(np.stack([g * 0.28, g * 1.0, g * 0.34], axis=2))
        cv2.putText(out, "IR ILLUM ON", (int(10 * sc), int(18 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * sc, (90, 255, 110), 1, cv2.LINE_AA)
        return out


# --------------------------------------------------------------------------- 7. ASCII art
class AsciiArt(Effect):
    name, short = "ASCII ART", "ASCII"

    def apply(self, img, t):
        h, w = img.shape[:2]
        cw = _nearest(REF.w / 160.0, (6, 8, 12))
        ch = cw * 2
        cols, rows = max(4, w // cw), max(4, h // ch)
        atlas = glyph_atlas(_RAMP, cw, ch, True)
        small = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
        lum = _gray(small).astype(np.float32)
        lo, hi = float(lum.min()), float(lum.max())
        lum = np.power(np.clip((lum - lo) / max(30.0, hi - lo), 0, 1), 0.7)
        idx = np.clip(lum * (len(_RAMP) - 1), 0, len(_RAMP) - 1).astype(np.int32)
        glyphs = atlas[idx].transpose(0, 2, 1, 3).reshape(rows * ch, cols * cw)
        color = _clip8(small.astype(np.float32) * 1.7 + 70)
        color = cv2.resize(color, (cols * cw, rows * ch), interpolation=cv2.INTER_NEAREST)
        txt = (color.astype(np.float32) * (glyphs.astype(np.float32) / 255.0)[..., None])
        out = np.zeros((h, w, 3), np.uint8)
        gh, gw = min(h, rows * ch), min(w, cols * cw)
        out[:gh, :gw] = _clip8(txt[:gh, :gw])
        return out


# --------------------------------------------------------------------------- 8. cyberpunk hologram
class Hologram(Effect):
    name, short = "CYBER HOLOGRAM", "HOLO"

    def __init__(self):
        pos = [0.0, 0.45, 0.80, 1.0]
        rgb = [(12, 0, 48), (255, 0, 170), (0, 240, 255), (255, 255, 255)]
        xs = np.arange(256) / 255.0
        lut = np.zeros((256, 1, 3), np.uint8)
        for c in range(3):
            lut[:, 0, 2 - c] = _clip8(np.interp(xs, pos, [s[c] for s in rgb]))
        self._lut = lut

    def apply(self, img, t):
        h, w = img.shape[:2]
        sc = _scale(h)
        g = cv2.convertScaleAbs(_gray(img), alpha=1.25, beta=-22)
        grad = cv2.LUT(cv2.merge([g, g, g]), self._lut)
        mix = cv2.addWeighted(grad, 0.82, img, 0.18, 0)
        s = max(2, int(5 * _u()))  # chromatic aberration
        mix[..., 2] = np.roll(mix[..., 2], s, axis=1)
        mix[..., 0] = np.roll(mix[..., 0], -s, axis=1)
        e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 140)
        mix = cv2.add(mix, cv2.merge([e, e, np.zeros_like(e)]))  # cyan outlines

        m = mix.astype(np.float32)
        ox, oy = self.origin
        ys = np.arange(h, dtype=np.float32) + oy
        period = max(3.0, 4.0 * sc)
        m *= (0.80 + 0.20 * np.sin((ys + t * 60.0) * (2 * math.pi / period)))[:, None, None]
        y0 = ((t * 0.35) % 1.25 - 0.12) * REF.h  # travelling scan band (screen-locked)
        m += (70.0 * np.exp(-(((ys - y0) / (0.04 * REF.h)) ** 2)))[:, None, None]
        step = _nearest(24 * _u(), (16, 24, 32))
        m[(-oy) % step::step, :, :2] += 34  # holographic grid (anchored in screen space)
        m[:, (-ox) % step::step, :2] += 34
        m *= 0.93 + 0.07 * math.sin(t * 53.0) * float(_RNG.uniform(0.4, 1.0))
        return _clip8(m)


# --------------------------------------------------------------------------- 9. gaussian blur
class GaussianBlur(Effect):
    name, short = "GAUSSIAN BLUR", "BLUR"

    def apply(self, img, t):
        h, w = img.shape[:2]
        sigma = max(5.0, 16.0 * _u())
        small = cv2.resize(img, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / 2.0)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- 10. glitch
class Glitch(Effect):
    name, short = "GLITCH DISTORTION", "GLITCH"

    def __init__(self):
        self._burst_until = 0.0

    def apply(self, img, t):
        h, w = img.shape[:2]
        rng = _RNG
        if t > self._burst_until and rng.random() < 0.05:
            self._burst_until = t + float(rng.uniform(0.12, 0.40))
        burst = t < self._burst_until
        out = img.copy()

        n = int(rng.integers(10, 22)) if burst else int(rng.integers(0, 3))
        max_dx = max(2, w // (5 if burst else 14))
        for _ in range(n):  # horizontal slice displacement
            y = int(rng.integers(0, max(1, h - 2)))
            hh = int(rng.integers(2, max(3, h // (8 if burst else 25))))
            out[y:y + hh] = np.roll(out[y:y + hh], int(rng.integers(-max_dx, max_dx + 1)), axis=1)

        s = int(rng.integers(max(1, w // 80), max(2, w // 18))) if burst else max(1, w // 200)
        out[..., 2] = np.roll(out[..., 2], s, axis=1)  # RGB split
        out[..., 0] = np.roll(out[..., 0], -s, axis=1)

        if burst:  # corrupted macro-blocks
            for _ in range(int(rng.integers(2, 6))):
                bw = int(rng.integers(max(2, w // 12), max(3, w // 3)))
                bh = int(rng.integers(max(2, h // 30), max(3, h // 6)))
                x, y = int(rng.integers(0, max(1, w - bw))), int(rng.integers(0, max(1, h - bh)))
                sx, sy = int(rng.integers(0, max(1, w - bw))), int(rng.integers(0, max(1, h - bh)))
                blk = out[sy:sy + bh, sx:sx + bw].copy()
                r = rng.random()
                if r < 0.35:
                    blk = 255 - blk
                elif r < 0.7:
                    blk = blk[..., ::-1]
                out[y:y + bh, x:x + bw] = blk
            for _ in range(int(rng.integers(3, 9))):  # bright noise lines
                y = int(rng.integers(0, h))
                out[y, :] = np.maximum(out[y, :], int(rng.integers(120, 255)))
        out[::3] = (out[::3] * 0.86).astype(np.uint8)
        return out


# --------------------------------------------------------------------------- 11. matrix
class MatrixRain(Effect):
    name, short = "MATRIX DIGITAL RAIN", "MATRIX"
    CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ=+*<>:.@#$%&"
    MAXC, MAXR = 512, 256

    def __init__(self):
        r = np.random.default_rng(7)
        self.speed = r.uniform(6, 20, self.MAXC).astype(np.float32)
        self.off = r.uniform(0, 400, self.MAXC).astype(np.float32)
        self.tail = r.integers(8, 26, self.MAXC).astype(np.float32)
        self.base = r.integers(0, len(self.CHARS), (self.MAXR, self.MAXC))
        self.mul = r.integers(1, 6, self.MAXC)

    def apply(self, img, t):
        h, w = img.shape[:2]
        cw = _nearest(12 * _u(), (8, 12, 16))
        ch = {8: 12, 12: 16, 16: 24}[cw]
        cols, rows = min(w // cw, self.MAXC), min(h // ch, self.MAXR)
        cols, rows = max(cols, 2), max(rows, 2)
        atlas = glyph_atlas(self.CHARS, cw, ch, False)
        small = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
        lum = _gray(small).astype(np.float32) / 255.0

        ox, oy = self.origin
        c_idx = (ox // cw + np.arange(cols)) % self.MAXC
        r_idx = (oy // ch + np.arange(rows)) % self.MAXR
        tot_rows = max(rows, int(REF.h // ch))
        tail = self.tail[c_idx]
        pos = (self.off[c_idx] + self.speed[c_idx] * t) % (tot_rows + tail)
        d = pos[None, :] - (oy // ch + np.arange(rows, dtype=np.float32))[:, None]
        body = (d >= 0) & (d < tail[None, :])
        inten = np.where(body, 1.0 - d / tail[None, :], 0.0).astype(np.float32)
        inten = np.clip(inten * (0.45 + 1.1 * lum), 0, 1)  # figure shows through the rain
        head = body & (d < 1.0)

        idx = (self.base[np.ix_(r_idx, c_idx)] + int(t * 9) * self.mul[c_idx][None, :]) % len(self.CHARS)
        gl = atlas[idx].transpose(0, 2, 1, 3).reshape(rows * ch, cols * cw).astype(np.float32) / 255.0
        col = np.stack([inten * 0.25, inten, inten * 0.12], axis=2)
        col[head] = (0.85, 1.0, 0.85)
        col = cv2.resize(col, (cols * cw, rows * ch), interpolation=cv2.INTER_NEAREST)
        rain = col * gl[..., None] * 255.0
        rain = rain + 0.7 * cv2.GaussianBlur(rain, (0, 0), cw * 0.6)

        lum_full = _gray(img).astype(np.float32)
        out = np.stack([lum_full * 0.04, lum_full * 0.26, lum_full * 0.07], axis=2)
        gh, gw = min(h, rows * ch), min(w, cols * cw)
        out[:gh, :gw] += rain[:gh, :gw]
        return _clip8(out)


# --------------------------------------------------------------------------- 12. high-contrast B/W
class HighContrastBW(Effect):
    name, short = "HIGH-CONTRAST B/W", "B/W"

    def apply(self, img, t):
        h, w = img.shape[:2]
        g = cv2.GaussianBlur(_gray(img), (3, 3), 0)
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        frac = float(bw.mean()) / 255.0
        if frac < 0.03 or frac > 0.97:  # degenerate lighting -> local threshold
            block = int(max(15, (min(w, h) // 8) | 1))
            bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block, 6)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


def build_effects() -> List[Effect]:
    return [Pixelate(), Edges(), Negative(), Grayscale(), Thermal(), NightVision(), AsciiArt(),
            Hologram(), GaussianBlur(), Glitch(), MatrixRain(), HighContrastBW()]
