"""Engine của worker mt-asr: nạp model khi cần, chạy VAD → (Nemotron) → Qwen3-ASR, tự nhả model khi rảnh.

Mọi thao tác MLX (nạp, suy luận, nhả) chạy trên MỘT luồng riêng, vì vậy chỉ một job dùng GPU tại một thời điểm.
Không ghi audio ra đĩa: giải mã bằng ffmpeg qua pipe (stdin → stdout).
"""
import asyncio, gc, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "prototype"))
from transcribe import (SR, VAD_REPO, ASR_REPO, DIAR_REPO, segment,  # noqa: E402
                        split_at_speaker_change, label_speakers)

LANGS = {"vi": "Vietnamese", "en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
         "fr": "French", "de": "German", "es": "Spanish"}


# Khi ép ngôn ngữ (vd Vietnamese), Qwen3-ASR hay DỊCH câu tiếng Anh sang tiếng Việt. Prompt này giữ nguyên ngôn ngữ nói.
# Đo 29/11/2026: FLEURS vi 100 câu WER 6,41% → 6,69%; Alice EN 120 s: 94 → 0 ký tự tiếng Việt lẫn vào.
ANTI_TRANSLATE_PROMPT = ("The audio is a meeting in Vietnamese that may switch to English. Transcribe verbatim, "
                         "writing every word in the language it is spoken. Never translate.")


class DecodeError(ValueError):
    pass


def decode_bytes(data: bytes) -> np.ndarray:
    """Giải mã bytes audio/video bất kỳ thành float32 mono 16 kHz, hoàn toàn trong bộ nhớ."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SR),
                        "-f", "f32le", "pipe:1"], input=data, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        msg = p.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["không đọc được audio"]
        raise DecodeError(msg[0])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def map_language(lang):
    if not lang or lang == "auto":
        return None
    return LANGS.get(lang.lower(), lang)  # cho phép truyền thẳng tên Qwen, vd "Vietnamese"


class Engine:
    def __init__(self, idle_release_s=600.0, max_seg_s=25.0, anti_translate=True):
        self.idle_release_s = idle_release_s
        self.anti_translate = anti_translate
        self.max_seg_s = max_seg_s
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self._vad = self._asr = self._dia = None
        self._busy = 0
        self.last_used = 0.0
        self.loads = 0

    # ---------- chạy trên luồng MLX ----------
    def _ensure(self, need_diar):
        from mlx_audio.vad import load as load_vad
        from mlx_audio.stt.utils import load_model
        if self._vad is None:
            self._vad = load_vad(VAD_REPO)
            self._asr = load_model(ASR_REPO)
            self.loads += 1
        if need_diar and self._dia is None:
            self._dia = load_vad(DIAR_REPO, strict=True)
            self._dia.set_streaming_config("offline")

    def _release(self):
        import mlx.core as mx
        self._vad = self._asr = self._dia = None
        gc.collect()
        mx.clear_cache()

    def _transcribe(self, audio, language, diarize, hotwords):
        import mlx.core as mx
        t0 = time.time()
        self._ensure(diarize)
        t_load = time.time() - t0
        mx.reset_peak_memory()
        t = time.time(); segs = segment(audio, self._vad, self.max_seg_s); t_vad = time.time() - t
        diar, t_diar = [], 0.0
        if diarize and segs:
            t = time.time()
            r = self._dia.generate(mx.array(audio), sample_rate=SR, threshold=0.5, min_duration=0.25, merge_gap=0.3)
            diar = [dict(start=round(float(d.start), 2), end=round(float(d.end), 2), speaker=int(d.speaker))
                    for d in r.segments]
            segs = split_at_speaker_change(segs, diar)
            t_diar = time.time() - t
        rows, langs = [], {}
        t = time.time()
        for s, e in segs:
            sp = ANTI_TRANSLATE_PROMPT if (self.anti_translate and language is not None) else None
            r = self._asr.generate(audio[s:e], language=language, hotwords=hotwords, system_prompt=sp)
            text = (r.text or "").strip()
            if text:
                rows.append(dict(start=round(s / SR, 2), end=round(e / SR, 2), text=text))
                rl = getattr(r, "language", None)  # Qwen trả list tên ngôn ngữ theo chunk, vd ["Vietnamese"]
                for name in (rl if isinstance(rl, list) else [rl]):
                    if isinstance(name, str) and name:
                        langs[name] = langs.get(name, 0) + (e - s)
        t_asr = time.time() - t
        if diar:
            label_speakers(rows, diar)
        stats = dict(audio_s=round(len(audio) / SR, 2), segments=len(segs), load_s=round(t_load, 2),
                     vad_s=round(t_vad, 2), diar_s=round(t_diar, 2), asr_s=round(t_asr, 2),
                     total_s=round(time.time() - t0, 2), peak_mem_gb=round(mx.get_peak_memory() / 1e9, 2))
        detected = max(langs, key=langs.get) if langs else (language or None)
        return dict(segments=rows, text=" ".join(r["text"] for r in rows), stats=stats, language=detected)

    # ---------- API async ----------
    async def transcribe(self, audio, language="Vietnamese", diarize=False, hotwords=None):
        loop = asyncio.get_running_loop()
        self._busy += 1
        try:
            return await loop.run_in_executor(self._ex, self._transcribe, audio, language, diarize, hotwords)
        finally:
            self._busy -= 1
            self.last_used = time.time()

    async def warmup(self, diarize=True):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._ex, self._ensure, diarize)
        self.last_used = time.time()

    async def release_if_idle(self):
        if self.loaded and not self._busy and time.time() - self.last_used >= self.idle_release_s:
            await asyncio.get_running_loop().run_in_executor(self._ex, self._release)
            return True
        return False

    async def idle_loop(self, every_s=15.0):
        while True:
            await asyncio.sleep(every_s)
            await self.release_if_idle()

    @property
    def loaded(self):
        return self._vad is not None

    def status(self):
        return dict(anti_translate=self.anti_translate, loaded=self.loaded, diarizer_loaded=self._dia is not None, busy=self._busy,
                    idle_s=round(time.time() - self.last_used, 1) if self.last_used else None,
                    idle_release_s=self.idle_release_s, loads=self.loads,
                    models=dict(vad=VAD_REPO, asr=ASR_REPO, diarizer=DIAR_REPO))
