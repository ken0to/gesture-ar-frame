# GESTURE//FRAME — gesture-controlled AR window

Form a rectangle in mid-air with both hands; the live webcam footage **inside** it is filtered in
real time, everything outside stays untouched. Python · OpenCV · MediaPipe Hand Landmarker · NumPy.
Runs fully locally (CPU, Apple Silicon fine), no cloud/paid APIs.

## Run
```bash
./run.sh                 # first run creates .venv, installs deps, fetches the hand model
./run.sh --camera 1      # other camera index (e.g. if Continuity Camera grabbed 0)
./run.sh --video clip.mp4  # try it on a video file instead of the webcam
./run.sh --max-patch 640   # faster, lower-res filter patch
.venv/bin/python main.py --selftest   # offline tests, no camera
```
macOS asks for camera permission for your terminal on first launch
(System Settings → Privacy & Security → Camera).

## Gestures
| Gesture | Action |
|---|---|
| **Both hands**: thumb + index extended, other fingers curled, hold ~0.35 s | Create a 4-corner frame anchored to your four fingertips |
| Move / spread / skew / rotate your hands | Dynamically reshape, stretch, and move the polygon |
| **Pinch** thumb + index together on one hand | Merge that side's two corners into a **3-corner triangle** |
| **Twist** one hand upside-down (thumb above index) | Cross the edges into a **twisted bow-tie** |
| Drop or change a hand | Frame **locks** in place (so a free hand can give commands) |
| Form the pose again (0.15 s) | Re-grab the frame |
| ✌ Peace (index + middle) | Next filter |
| 3 fingers (index + middle + ring) | Previous filter |
| Open palm (all 5 fingers), hold 1 s | Freeze / unfreeze frame position (video stays live real-time) |
| Fist, hold 1 s | Dismiss the frame |

Hands stay clean by default (no landmark dots or skeleton).

Keyboard: **any key** toggles the entire menu & UI visible/hidden · `q`/`Esc` quit ·
`Shift+F` fullscreen · `Shift+S` snapshot (→ `captures/`) · `Shift+D` debug hand overlay ·
`Shift+C` demo frame.

## Filters (12)
Pixelation · Edge detection · Negative · Grayscale · Thermal vision · Night vision · ASCII art ·
Cyber hologram · Gaussian blur · Glitch distortion · Matrix digital rain · High-contrast B/W.

## How it works
* `hands.py` – MediaPipe Hand Landmarker (Tasks API, VIDEO mode), identity tracking, One-Euro
  smoothing of all 21 landmarks, rotation-invariant finger states, **time-based debounced** gesture labels.
* `geometry.py` – fits an oriented rectangle from the hands (L: corner method; C: min-area rect),
  resolves the 90° ambiguity for continuous rotation, One-Euro smooths the rectangle.
* `controller.py` – state machine (acquire → track → lock → re-engage), hold timers, cooldowns.
* `effects.py` – filters run on an **upright patch** (perspective-warped rectangle content), so
  grids/glyphs/rain rotate with the frame. `render.py` warps the result back and pastes it with a
  polygon mask: pixels outside the rectangle are never modified (verified by the self-test).
* Freeze stores the patch; it keeps moving/resizing with the frame like a photo.

## Tuning
Thresholds live at the top of `controller.py` (hold times) and `hands.py` (`LABEL_DEBOUNCE`,
finger-extension ratios in `finger_states`). One-Euro parameters: `Hand.__init__` and `VirtualFrame.__init__`.
