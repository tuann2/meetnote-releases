"""Backend GGUF cho worker mt-asr chạy qua transcribe.cpp (libtranscribe.dylib, Metal).

Thiết kế cho 2 mục tiêu cùng lúc trên macOS Apple Silicon:
  1. Realtime / MeetNote (chunk <= max_seg_s, thường 5–15 s): chạy trực tiếp trên session
     cố định (`bs=1`, `n_ctx=1024`) → RAM riêng ~0,41 GiB (trọng số mmap ~2,03 GiB), ~19x RT.
  2. File dài (> max_seg_s): tự cắt theo khoảng lặng RMS (thuần NumPy, không nạp MLX/VAD)
     rồi mở session tạm để chạy `run_batch` theo nhóm `batch_size` (mặc định 8 → ~41x RT),
     đóng session tạm ngay khi xong để trả bộ đệm batch về hệ điều hành.
"""
from __future__ import annotations

import asyncio
import atexit
import gc
import logging
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from .engine import ANTI_TRANSLATE_PROMPT, LANGS, SR

log = logging.getLogger("mt_asr.gguf")

DEFAULT_GGUF_LIB = os.path.expanduser("~/llm-lab/runtimes/transcribe-cpp/lib/libtranscribe.dylib")
DEFAULT_GGUF_MODEL = os.path.expanduser("~/llm-lab/runtimes/transcribe-cpp/models/Qwen3-ASR-1.7B-Q8_0.gguf")

# Ánh xạ hai chiều giữa tên ngôn ngữ tiếng Anh (app.py / OpenAI verbose_json) và mã ISO của transcribe.cpp.
_NAME_TO_ISO = {name.lower(): iso for iso, name in LANGS.items()}
_ISO_TO_NAME = {iso: name for iso, name in LANGS.items()}


def to_iso_language(lang: Optional[str]) -> Optional[str]:
    """Chuyển tên ngôn ngữ ('Vietnamese') hoặc mã ISO ('vi') sang mã ISO cho transcribe.cpp."""
    if not lang:
        return None
    low = lang.strip().lower()
    if low == "auto":
        return None
    if low in _ISO_TO_NAME:
        return low
    return _NAME_TO_ISO.get(low, low)


def from_iso_language(code: Optional[str]) -> Optional[str]:
    """Chuyển mã ISO ('vi') trả về từ transcribe.cpp sang tên tiếng Anh ('Vietnamese')."""
    if not code:
        return None
    low = code.strip().lower()
    return _ISO_TO_NAME.get(low, code)


def segment_rms(
    audio: np.ndarray,
    max_seg_s: float = 20.0,
    soft_window_s: float = 14.0,
    min_seg_s: float = 1.0,
    silence_rms: float = 0.006,
    min_silence_s: float = 0.30,
    frame_ms: int = 20,
    sr: int = SR,
) -> list[tuple[int, int]]:
    """Cắt audio thành các đoạn <= max_seg_s theo thung lũng RMS (thuần NumPy, không cần MLX).

    - Audio ngắn hơn hoặc bằng `max_seg_s` (toàn bộ chunk realtime của MeetNote) giữ nguyên 1 đoạn.
    - Audio dài: ưu tiên cắt tại khoảng lặng >= `min_silence_s` sau `soft_window_s`;
      nếu không có khoảng lặng trước `max_seg_s`, cắt tại khung RMS thấp nhất trong [soft_window_s, max_seg_s].
    """
    n = len(audio)
    if n == 0:
        return []
    max_samples = int(max_seg_s * sr)
    if n <= max_samples:
        return [(0, n)]

    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = (n + frame_len - 1) // frame_len
    pad = n_frames * frame_len - n
    padded = np.pad(audio, (0, pad)) if pad else audio
    frames = padded.reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))

    max_f = max(1, int(max_seg_s * 1000 / frame_ms))
    soft_f = max(1, min(max_f - 1, int(soft_window_s * 1000 / frame_ms)))
    min_f = max(1, int(min_seg_s * 1000 / frame_ms))
    sil_need = max(1, int(min_silence_s * 1000 / frame_ms))

    segs: list[tuple[int, int]] = []
    start_f = 0
    while start_f < n_frames:
        rem = n_frames - start_f
        if rem <= max_f:
            s_idx = start_f * frame_len
            e_idx = n
            if e_idx > s_idx:
                segs.append((s_idx, e_idx))
            break

        # Tìm chuỗi im lặng >= sil_need trong cửa sổ [start_f + soft_f, start_f + max_f]
        cut_f: Optional[int] = None
        run = 0
        win_lo = start_f + soft_f
        win_hi = min(n_frames, start_f + max_f)
        for f in range(win_lo, win_hi):
            if rms[f] < silence_rms:
                run += 1
                if run >= sil_need:
                    cut_f = f - run // 2
                    break
            else:
                run = 0

        if cut_f is None:
            # Không gặp khoảng lặng rõ: cắt tại khung êm nhất trong nửa sau đoạn
            search_lo = start_f + max(min_f, soft_f)
            rel = int(np.argmin(rms[search_lo:win_hi]))
            cut_f = search_lo + rel

        cut_f = max(start_f + min_f, min(win_hi, cut_f))
        segs.append((start_f * frame_len, min(n, cut_f * frame_len)))
        start_f = cut_f

    return segs


def _load_transcribe_cpp(library_path: Optional[str]):
    """Thiết lập TRANSCRIBE_LIBRARY (nếu có sẵn) rồi import transcribe_cpp."""
    lib = library_path or os.environ.get("TRANSCRIBE_LIBRARY")
    if not lib and os.path.exists(DEFAULT_GGUF_LIB):
        lib = DEFAULT_GGUF_LIB
    if lib:
        os.environ["TRANSCRIBE_LIBRARY"] = lib
    import transcribe_cpp

    # Tắt log biên dịch Metal ồn ào, chỉ giữ lỗi thật (ERROR)
    def _log_handler(level, msg):
        if str(level).lower() in ("error", "fatal") or (isinstance(level, int) and level >= 5):
            log.warning("transcribe.cpp: %s", msg)

    transcribe_cpp.set_log_callback(_log_handler)
    return transcribe_cpp


class GgufEngine:
    """Engine ASR dùng transcribe.cpp + Qwen3-ASR-1.7B GGUF (Metal, mmap, idle-release)."""

    def __init__(
        self,
        model_path: str = DEFAULT_GGUF_MODEL,
        *,
        library_path: Optional[str] = None,
        backend: str = "metal",
        n_ctx: int = 1024,
        batch_size: int = 8,
        max_seg_s: float = 20.0,
        idle_release_s: float = 600.0,
        anti_translate: bool = True,
        no_mmap: bool = False,
    ):
        self.model_path = os.path.expanduser(model_path)
        self.library_path = os.path.expanduser(library_path) if library_path else None
        self.backend = backend
        self.n_ctx = int(n_ctx)
        self.batch_size = max(1, int(batch_size))
        self.max_seg_s = float(max_seg_s)
        self.idle_release_s = float(idle_release_s)
        self.anti_translate = bool(anti_translate)
        self.no_mmap = bool(no_mmap)

        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf")
        self._tc = None
        self._model = None
        self._session = None
        self._busy = 0
        self.last_used = 0.0
        self.loads = 0
        # Giải phóng Metal residency sets trước khi C++ static destructors chạy lúc thoát tiến trình.
        ref = weakref.ref(self)
        atexit.register(lambda: ref() and ref()._release())

    def _ensure(self) -> None:
        if self._model is not None and self._session is not None:
            return
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Không tìm thấy model GGUF: {self.model_path}")
        if self._tc is None:
            self._tc = _load_transcribe_cpp(self.library_path)
        self._model = self._tc.Model(
            self.model_path,
            backend=self.backend,
            no_mmap=self.no_mmap,
        )
        self._session = self._model.session(n_ctx=self.n_ctx)
        self.loads += 1

    def _release(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            finally:
                self._session = None
        if self._model is not None:
            try:
                self._model.close()
            finally:
                self._model = None
        gc.collect()

    def _run_one(self, pcm: np.ndarray, iso_lang: Optional[str], hotwords, prompt: Optional[str]):
        try:
            return self._session.run(
                pcm,
                language=iso_lang,
                vocabulary=hotwords,
                prompt=prompt,
            )
        except self._tc.OutputTruncated as exc:
            if exc.partial_result is not None:
                log.warning("gguf output truncated; keeping partial transcript")
                return exc.partial_result
            raise

    def _run_group(self, sess, pcms: list[np.ndarray], iso_lang: Optional[str], hotwords, prompt: Optional[str]):
        results = sess.run_batch(
            pcms,
            language=iso_lang,
            vocabulary=hotwords,
            prompt=prompt,
            return_exceptions=True,
        )
        out = []
        for idx, res in enumerate(results):
            if isinstance(res, Exception):
                partial = getattr(res, "partial_result", None)
                if partial is not None:
                    log.warning("gguf batch[%d] truncated; keeping partial transcript", idx)
                    out.append(partial)
                else:
                    raise res
            else:
                out.append(res)
        return out

    def _transcribe(self, audio: np.ndarray, language: Optional[str], diarize: bool, hotwords):
        t0 = time.perf_counter()
        self._ensure()
        t_load = time.perf_counter() - t0

        pcm_all = np.ascontiguousarray(audio, dtype=np.float32)
        t_seg0 = time.perf_counter()
        segs = segment_rms(pcm_all, max_seg_s=self.max_seg_s)
        t_seg = time.perf_counter() - t_seg0

        iso_lang = to_iso_language(language)
        prompt = ANTI_TRANSLATE_PROMPT if (self.anti_translate and iso_lang is not None) else None

        rows = []
        langs: dict[str, int] = {}
        t_asr0 = time.perf_counter()

        if len(segs) == 1:
            s, e = segs[0]
            res = self._run_one(pcm_all[s:e], iso_lang, hotwords, prompt)
            txt = (res.text or "").strip()
            if txt:
                rows.append(dict(start=round(s / SR, 2), end=round(e / SR, 2), text=txt))
                det = from_iso_language(res.language)
                if det:
                    langs[det] = langs.get(det, 0) + (e - s)
        elif len(segs) > 1:
            use_bs = min(self.batch_size, len(segs))
            if use_bs > 1:
                # Mở session tạm cho batch dài rồi đóng ngay để trả ~1 GiB Metal scratch buffer về macOS,
                # giữ RAM nền của session cố định ở ~0,41 GiB.
                with self._model.session(n_ctx=self.n_ctx) as batch_sess:
                    for b0 in range(0, len(segs), use_bs):
                        group = segs[b0 : b0 + use_bs]
                        pcms = [pcm_all[s:e] for s, e in group]
                        results = self._run_group(batch_sess, pcms, iso_lang, hotwords, prompt)
                        for (s, e), res in zip(group, results):
                            txt = (res.text or "").strip()
                            if txt:
                                rows.append(dict(start=round(s / SR, 2), end=round(e / SR, 2), text=txt))
                                det = from_iso_language(res.language)
                                if det:
                                    langs[det] = langs.get(det, 0) + (e - s)
            else:
                for s, e in segs:
                    res = self._run_one(pcm_all[s:e], iso_lang, hotwords, prompt)
                    txt = (res.text or "").strip()
                    if txt:
                        rows.append(dict(start=round(s / SR, 2), end=round(e / SR, 2), text=txt))
                        det = from_iso_language(res.language)
                        if det:
                            langs[det] = langs.get(det, 0) + (e - s)

        t_asr = time.perf_counter() - t_asr0
        stats = dict(
            backend="gguf",
            audio_s=round(len(pcm_all) / SR, 2),
            segments=len(segs),
            load_s=round(t_load, 2),
            vad_s=round(t_seg, 3),
            diar_s=0.0,
            asr_s=round(t_asr, 2),
            total_s=round(time.perf_counter() - t0, 2),
            n_ctx=self.n_ctx,
            batch_size=self.batch_size if len(segs) > 1 else 1,
        )
        detected = max(langs, key=langs.get) if langs else (language or None)
        return dict(segments=rows, text=" ".join(r["text"] for r in rows), stats=stats, language=detected)

    # ---------- API async (giống hệt mt_asr.engine.Engine) ----------
    async def transcribe(self, audio, language="Vietnamese", diarize=False, hotwords=None):
        loop = asyncio.get_running_loop()
        self._busy += 1
        try:
            return await loop.run_in_executor(self._ex, self._transcribe, audio, language, diarize, hotwords)
        finally:
            self._busy -= 1
            self.last_used = time.time()

    async def warmup(self, diarize=False):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._ex, self._ensure)
        self.last_used = time.time()

    async def release_if_idle(self):
        if self.loaded and not self._busy and time.time() - self.last_used >= self.idle_release_s:
            await asyncio.get_running_loop().run_in_executor(self._ex, self._release)
            return True
        return False

    async def close(self):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._ex, self._release)

    async def idle_loop(self, every_s=15.0):
        while True:
            await asyncio.sleep(every_s)
            await self.release_if_idle()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def status(self) -> dict:
        return dict(
            backend="gguf",
            anti_translate=self.anti_translate,
            loaded=self.loaded,
            diarizer_loaded=False,
            busy=self._busy,
            idle_s=round(time.time() - self.last_used, 1) if self.last_used else None,
            idle_release_s=self.idle_release_s,
            loads=self.loads,
            n_ctx=self.n_ctx,
            batch_size=self.batch_size,
            models=dict(asr=Path(self.model_path).name, model_path=self.model_path),
        )
