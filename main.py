#!/usr/bin/env python3
"""GESTURE//FRAME - gesture-controlled AR window with real-time filters."""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--video", type=str, default=None, help="use a video file instead of the webcam")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--model", type=str, default=os.path.join(HERE, "hand_landmarker.task"))
    ap.add_argument("--no-mirror", action="store_true", help="disable selfie mirroring")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--max-patch", type=int, default=1280,
                    help="max side (px) of the filter working ROI; lower = faster")
    ap.add_argument("--selftest", action="store_true", help="run offline self-tests (no camera)")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.selftest:
        from tests.selftest import run_all
        return run_all()
    if not os.path.exists(args.model):
        sys.exit("Model not found: %s\nDownload it with:\n  curl -L -o hand_landmarker.task "
                 "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                 % args.model)
    from gesture_frame.app import run
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
