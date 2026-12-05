#!/usr/bin/env bash
# One-time setup: create venv, install deps, download MediaPipe models.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q -r requirements.txt
mkdir -p models
base=https://storage.googleapis.com/mediapipe-models
[ -f models/face_landmarker.task ] || curl -sSfL -o models/face_landmarker.task \
  $base/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
[ -f models/selfie_multiclass_256x256.tflite ] || curl -sSfL -o models/selfie_multiclass_256x256.tflite \
  $base/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
echo "Setup done. Run: ./run.sh"
