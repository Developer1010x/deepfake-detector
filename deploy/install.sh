#!/usr/bin/env bash
# Bare-metal install, no containers. Run from anywhere, as a normal user:
#   deploy/install.sh             environment, hardware check and tests
#   deploy/install.sh --service   the same, then a systemd service (Linux, uses sudo)
# PYTHON=python3.12 picks the interpreter (3.11 or newer).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=$PWD
PY=${PYTHON:-python3}

"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' ||
  { echo "Python 3.11+ needed; set PYTHON=/path/to/python3.12" >&2; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip >/dev/null

# PyPI's Linux x86-64 torch wheels include CUDA, so NVIDIA hosts need only a driver.
.venv/bin/python -m pip install -q -r requirements.txt
command -v ffmpeg >/dev/null || echo "note: ffmpeg not found; only WAV audio will work"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  # A GPU that PyTorch cannot see would otherwise mean silently running on CPU.
  DEEPFAKE_DEVICE=${DEEPFAKE_DEVICE:-cuda} .venv/bin/python -m deepfake_detector.device
else
  .venv/bin/python -m deepfake_detector.device
fi
REQUIRE_MODELS=1 .venv/bin/python -m pytest

if [ "${1:-}" = "--service" ]; then
  [ "$(uname)" = Linux ] || { echo "--service needs Linux with systemd" >&2; exit 1; }
  mkdir -p .cache/torch
  TORCH_HOME="$DIR/.cache/torch" .venv/bin/python -c 'from deepfake_detector.image import deep_features as d; d._backbone()'
  sed -e "s|@DIR@|$DIR|g" -e "s|@USER@|$(id -un)|g" deploy/deepfake-detector.service |
    sudo tee /etc/systemd/system/deepfake-detector.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable deepfake-detector
  sudo systemctl restart deepfake-detector
  curl -fsS --retry 20 --retry-delay 2 --retry-connrefused http://127.0.0.1:8000/healthz; echo
fi
