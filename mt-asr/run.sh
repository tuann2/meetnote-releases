#!/bin/sh
# Chạy worker mt-asr ở 127.0.0.1:8790. Tham số thêm được chuyển tiếp, vd: ./run.sh --warmup --idle-release 900
cd "$(dirname "$0")/worker" && exec ../.venv/bin/python -m mt_asr "$@"
