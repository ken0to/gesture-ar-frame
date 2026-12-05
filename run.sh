#!/usr/bin/env bash
# Launch GESTURE//FRAME using the local virtualenv (creates it on first run).
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
if [ ! -f hand_landmarker.task ]; then
  curl -L -o hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
fi
exec .venv/bin/python main.py "$@"
