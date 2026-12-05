#!/bin/sh
# Tạo môi trường Python cho mt-asr trong mt-asr/.venv. Cần python3.12 (hoặc 3.11+) và ffmpeg.
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3.12}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
command -v ffmpeg >/dev/null 2>&1 || { echo "Thiếu ffmpeg. Cài bằng: brew install ffmpeg" >&2; exit 1; }
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
echo "Xong. Chạy worker: ./run.sh --warmup"
