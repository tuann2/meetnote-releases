"""Chạy worker: bench/.venv/bin/python -m mt_asr (từ thư mục worker/) hoặc worker/run.sh

Token: biến MT_ASR_TOKEN, nếu không có thì đọc/tạo ~/.config/mt-asr/token (quyền 600).
"""
import argparse, ipaddress, logging, os, secrets, socket, sys

import uvicorn

from .app import create_app
from .gguf_engine import DEFAULT_GGUF_LIB, DEFAULT_GGUF_MODEL

TOKEN_FILE = os.path.expanduser("~/.config/mt-asr/token")


def load_token():
    t = os.environ.get("MT_ASR_TOKEN")
    if t:
        return t, "env MT_ASR_TOKEN"
    if os.path.exists(TOKEN_FILE):
        return open(TOKEN_FILE).read().strip(), TOKEN_FILE
    os.makedirs(os.path.dirname(TOKEN_FILE), mode=0o700, exist_ok=True)
    t = secrets.token_urlsafe(32)
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(t + "\n")
    return t, TOKEN_FILE + " (mới tạo)"


def is_loopback(host):
    try:
        return all(ipaddress.ip_address(a[4][0]).is_loopback for a in socket.getaddrinfo(host, None))
    except (socket.gaierror, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(prog="mt-asr")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--backend", choices=("gguf", "mlx"),
                    default=os.environ.get("MT_ASR_BACKEND") or ("gguf" if os.path.exists(DEFAULT_GGUF_MODEL) else "mlx"),
                    help="engine ASR: gguf (transcribe.cpp Metal, ít RAM & batch nhanh) hoặc mlx (mặc định: gguf nếu có model)")
    ap.add_argument("--model", default=os.environ.get("MT_ASR_GGUF_MODEL", DEFAULT_GGUF_MODEL),
                    help="đường dẫn file .gguf khi chạy --backend gguf")
    ap.add_argument("--lib", default=os.environ.get("TRANSCRIBE_LIBRARY", DEFAULT_GGUF_LIB),
                    help="đường dẫn libtranscribe.dylib khi chạy --backend gguf")
    ap.add_argument("--n-ctx", type=int, default=1024,
                    help="giới hạn KV context cho gguf (mặc định 1024, đủ cho chunk <= 25 s)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="cỡ batch cho file dài nhiều đoạn ở backend gguf (mặc định 8; chunk ngắn luôn chạy bs=1)")
    ap.add_argument("--max-seg-s", type=float, default=20.0,
                    help="độ dài tối đa mỗi đoạn khi cắt file dài (giây)")
    ap.add_argument("--idle-release", type=float, default=600, help="giây rảnh trước khi nhả model (mặc định 600)")
    ap.add_argument("--max-upload-mb", type=float, default=200)
    ap.add_argument("--default-language", default="vi",
                    help="ngôn ngữ khi client không gửi trường language (vd Humla chế độ Auto); 'auto' để Qwen tự nhận")
    ap.add_argument("--allow-origin", action="append", default=[], help="Origin được phép (vd tauri://localhost)")
    ap.add_argument("--no-anti-translate", action="store_true",
                    help="tắt prompt chống dịch khi ép ngôn ngữ (mặc định bật: giữ câu tiếng Anh là tiếng Anh)")
    ap.add_argument("--warmup", action="store_true", help="nạp model ngay khi khởi động")
    a = ap.parse_args()
    if not is_loopback(a.host):
        sys.exit(f"Từ chối nghe trên {a.host}: mt-asr chỉ cho phép địa chỉ loopback (quyết định 0005).")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    token, src = load_token()
    logging.getLogger("mt_asr").info("backend=%s; token từ %s; nghe http://%s:%d", a.backend, src, a.host, a.port)
    if a.backend == "gguf":
        from .gguf_engine import GgufEngine
        engine = GgufEngine(
            model_path=a.model,
            library_path=a.lib,
            n_ctx=a.n_ctx,
            batch_size=a.batch_size,
            max_seg_s=a.max_seg_s,
            idle_release_s=a.idle_release,
            anti_translate=not a.no_anti_translate,
        )
    else:
        from .engine import Engine
        engine = Engine(idle_release_s=a.idle_release, max_seg_s=a.max_seg_s, anti_translate=not a.no_anti_translate)
    app = create_app(engine, token, allowed_origins=a.allow_origin, max_upload_mb=a.max_upload_mb, warmup=a.warmup,
                     default_language=a.default_language)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
