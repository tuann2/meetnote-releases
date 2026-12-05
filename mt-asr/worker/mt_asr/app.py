"""HTTP API của mt-asr, tương thích một phần OpenAI `POST /v1/audio/transcriptions` (quyết định 0005).

Bảo mật: chỉ nghe localhost (kiểm ở __main__), bắt buộc Bearer token, từ chối request có header Origin
không nằm trong danh sách cho phép (chặn trang web gọi vào), không có CORS, không ghi audio ra đĩa.
"""
import asyncio, contextlib, hmac, json, logging

import starlette.formparsers
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .engine import DecodeError, decode_bytes, map_language

log = logging.getLogger("mt_asr")
FORMATS = {"json", "text", "srt", "vtt", "verbose_json", "diarized_json"}
MODEL_ID = "mt-asr-qwen3-1.7b"


def _ts(t, sep):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", sep)


def _err(status, message, code="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": code}}, status_code=status)


def create_app(engine, token, allowed_origins=(), max_upload_mb=200, idle_check_s=15.0, warmup=False,
               default_language="vi"):
    """default_language: dùng khi client KHÔNG gửi `language` (vd Humla ở chế độ Auto). "auto" = để Qwen tự nhận."""
    max_bytes = int(max_upload_mb * 1024 * 1024)
    # Giữ file upload trong RAM: Starlette mặc định đổ phần > 1 MB ra file tạm trên đĩa.
    starlette.formparsers.MultiPartParser.spool_max_size = max_bytes
    allowed = set(allowed_origins)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(engine.idle_loop(idle_check_s))
        if warmup:
            await engine.warmup(True)
        yield
        task.cancel()
        if hasattr(engine, "close"):
            await engine.close()

    app = FastAPI(title="mt-asr", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin is not None and origin not in allowed:
            return _err(403, "Origin không được phép", "forbidden")
        if request.url.path != "/health":
            auth = request.headers.get("authorization", "")
            given = auth[7:] if auth.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(given.encode(), token.encode()):
                return _err(401, "Thiếu hoặc sai token", "invalid_api_key")
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes + 1024 * 1024:
            return _err(413, f"File vượt {max_upload_mb} MB")
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/status")
    async def status():
        return engine.status()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/warmup")
    async def warmup(diarize: bool = True):
        await engine.warmup(diarize)
        return engine.status()

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        try:
            form = await request.form(max_part_size=max_bytes)
        except Exception as e:  # multipart hỏng hoặc phần quá lớn
            return _err(400, f"Không đọc được form: {e}")
        f = form.get("file")
        if f is None or not hasattr(f, "read"):
            return _err(400, "Thiếu trường 'file'")
        fmt = (form.get("response_format") or "json").lower()
        if fmt not in FORMATS:
            return _err(400, f"response_format không hỗ trợ: {fmt}")
        diarize = fmt == "diarized_json" or str(form.get("diarize", "")).lower() in ("1", "true", "yes")
        hot = form.get("hotwords")
        hotwords = [w.strip() for w in hot.split(",") if w.strip()] if hot else None
        data = await f.read()
        await f.close()
        try:
            audio = await asyncio.get_running_loop().run_in_executor(None, decode_bytes, data)
        except DecodeError as e:
            return _err(400, f"Không giải mã được audio: {e}")
        del data
        lang_in = form.get("language") or default_language
        qwen_lang = map_language(lang_in)
        r = await engine.transcribe(audio, qwen_lang, diarize, hotwords)
        # OpenAI verbose_json trả TÊN tiếng Anh viết thường ("vietnamese"), Humla dựa vào đó để nhận ngôn ngữ
        lang_name = (qwen_lang or r.get("language") or "").lower()
        log.info("transcribe audio_s=%s segments=%s total_s=%s diarize=%s",  # không log nội dung
                 r["stats"]["audio_s"], r["stats"]["segments"], r["stats"]["total_s"], diarize)
        segs = r["segments"]
        if fmt == "text":
            return PlainTextResponse(r["text"])
        if fmt in ("srt", "vtt"):
            sep = "," if fmt == "srt" else "."
            out = [] if fmt == "srt" else ["WEBVTT", ""]
            for i, s in enumerate(segs, 1):
                who = f"[{s['speaker']}] " if "speaker" in s else ""
                if fmt == "srt":
                    out.append(str(i))
                out += [f"{_ts(s['start'], sep)} --> {_ts(s['end'], sep)}", who + s["text"], ""]
            return PlainTextResponse("\n".join(out), media_type="text/plain; charset=utf-8")
        if fmt == "json":
            return {"text": r["text"]}
        seg_out = []
        for i, s in enumerate(segs):
            item = dict(id=i, start=s["start"], end=s["end"], text=s["text"])
            if "speaker" in s:
                item["speaker"] = s["speaker"]
                if fmt == "diarized_json":
                    item["type"] = "transcript.text.segment"
            seg_out.append(item)
        payload = {"task": "transcribe", "language": lang_name, "duration": r["stats"]["audio_s"],
                   "text": r["text"], "segments": seg_out, "x_mt_stats": r["stats"]}
        if r.get("words"):
            payload["words"] = r["words"]
        return payload

    return app
