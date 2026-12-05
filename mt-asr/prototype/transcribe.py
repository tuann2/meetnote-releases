"""Chép lời cuộc họp: Silero VAD cắt câu → Nemotron-3-Diarization tìm người nói, cắt câu tại chỗ đổi người
→ Qwen3-ASR-1.7B chép từng câu → JSON, SRT, TXT có timestamp và nhãn người nói.
Chạy hoàn toàn trên máy (MLX). Dùng venv mt-asr/.venv (tạo bằng setup.sh).

    transcribe.py AUDIO_HOẶC_VIDEO [--out THƯ_MỤC] [--lang Vietnamese|auto] [--max-seg 25] [--hotwords a,b,c] [--no-diar]
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

SR = 16000
FRAME = 512  # Silero 16 kHz: mỗi xác suất ứng với 32 ms
VAD_REPO = "mlx-community/silero-vad"
ASR_REPO = "mlx-community/Qwen3-ASR-1.7B-8bit"
DIAR_REPO = "mlx-community/Nemotron-3-Diarization"  # tối đa 8 người nói


def load_audio(path):
    """Giải mã mọi định dạng (mp4, m4a, wav…) thành float32 mono 16 kHz bằng ffmpeg."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def split_long(seg, probs, max_s, min_s=8.0):
    """Cắt đoạn dài hơn max_s ở khung có xác suất có tiếng thấp nhất trong khoảng [min_s, max_s]."""
    out, (s, e) = [], seg
    while (e - s) / SR > max_s:
        lo, hi = (s + int(min_s * SR)) // FRAME, (s + int(max_s * SR)) // FRAME
        cut = (lo + int(np.argmin(probs[lo:hi]))) * FRAME
        out.append((s, cut)); s = cut
    out.append((s, e))
    return out


def segment(audio, vad, max_s, gap_s=0.5, min_len_s=1.0):
    probs = np.array(vad.predict_proba(audio, sample_rate=SR)).reshape(-1)
    # dùng lại xác suất đã tính, tránh chạy VAD hai lần như get_speech_timestamps()
    ts = vad._probs_to_timestamps(probs, audio_len=len(audio), sample_rate=SR, threshold=vad.config.threshold,
                                  min_speech_duration_ms=vad.config.min_speech_duration_ms,
                                  min_silence_duration_ms=300, speech_pad_ms=150, return_seconds=False)
    # gộp các đoạn sát nhau thành câu dài tối đa max_s để Qwen có đủ ngữ cảnh
    merged = []
    for t in ts:
        s, e = t["start"], t["end"]
        if merged and (s - merged[-1][1]) / SR < gap_s and (e - merged[-1][0]) / SR <= max_s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    segs = [p for m in merged for p in split_long(m, probs, max_s)]
    return [s for s in segs if (s[1] - s[0]) / SR >= min_len_s or len(segs) == 1]


def split_at_speaker_change(segs, diar, min_part_s=1.0):
    """Cắt mỗi đoạn VAD tại chỗ diarization đổi người nói, để một câu ASR chỉ thuộc một người."""
    out = []
    for s, e in segs:
        ds = sorted((d for d in diar if d["end"] * SR > s and d["start"] * SR < e), key=lambda d: d["start"])
        cuts, prev = [], None
        for d in ds:
            if prev is not None and d["speaker"] != prev["speaker"]:
                c = int((max(prev["end"], d["start"]) + d["start"]) / 2 * SR) if d["start"] > prev["end"] else int(d["start"] * SR)
                if c - (cuts[-1] if cuts else s) >= min_part_s * SR and e - c >= min_part_s * SR:
                    cuts.append(c)
            if prev is None or d["end"] > prev["end"] or d["speaker"] != prev["speaker"]:
                prev = d
        b = [s] + cuts + [e]
        out += list(zip(b[:-1], b[1:]))
    return out


def label_speakers(rows, diar):
    """Gán câu cho người nói chiếm nhiều thời gian nhất trong câu; đánh số theo thứ tự xuất hiện."""
    for r in rows:
        tot = {}
        for d in diar:
            ov = min(r["end"], d["end"]) - max(r["start"], d["start"])
            if ov > 0:
                tot[d["speaker"]] = tot.get(d["speaker"], 0) + ov
        if tot:
            r["speaker"] = max(tot, key=tot.get)
            r["spk_share"] = round(tot[r["speaker"]] / sum(tot.values()), 2)
        else:  # diarization không thấy tiếng: lấy người nói gần nhất
            near = min(diar, key=lambda d: min(abs(d["start"] - r["end"]), abs(d["end"] - r["start"])), default=None)
            r["speaker"], r["spk_share"] = (near["speaker"] if near else -1), 0.0
    order = {}
    for r in rows:
        order.setdefault(r["speaker"], len(order) + 1)
        r["speaker"] = f"Người nói {order[r['speaker']]}"
    return rows


def fmt(t, srt=False):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",") if srt else (f"{h:d}:{m:02d}:{int(s):02d}" if h else f"{m:02d}:{int(s):02d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default="Vietnamese", help="'auto' để Qwen tự nhận ngôn ngữ từng câu")
    ap.add_argument("--max-seg", type=float, default=25.0, help="độ dài tối đa một đoạn gửi vào ASR (giây)")
    ap.add_argument("--hotwords", default=None, help="danh sách thuật ngữ, ngăn bằng dấu phẩy")
    ap.add_argument("--no-diar", action="store_true", help="bỏ bước phân biệt người nói")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import mlx.core as mx
    from mlx_audio.vad import load as load_vad
    from mlx_audio.stt.utils import load_model

    out = a.out or os.path.splitext(a.audio)[0] + "_transcript"
    os.makedirs(out, exist_ok=True)
    T = {}
    t = time.time(); audio = load_audio(a.audio); T["decode_s"] = time.time() - t
    dur = len(audio) / SR
    t = time.time(); vad = load_vad(VAD_REPO); asr = load_model(ASR_REPO)
    dia = None if a.no_diar else load_vad(DIAR_REPO, strict=True); T["load_s"] = time.time() - t
    mx.reset_peak_memory()
    t = time.time(); segs = segment(audio, vad, a.max_seg); T["vad_s"] = time.time() - t
    diar = []
    if dia is not None:
        t = time.time(); dia.set_streaming_config("offline")
        r = dia.generate(mx.array(audio), sample_rate=SR, threshold=0.5, min_duration=0.25, merge_gap=0.3)
        diar = [dict(start=round(float(d.start), 2), end=round(float(d.end), 2), speaker=int(d.speaker)) for d in r.segments]
        n_before = len(segs); segs = split_at_speaker_change(segs, diar); T["diar_s"] = time.time() - t
    lang = None if a.lang == "auto" else a.lang
    hot = [w.strip() for w in a.hotwords.split(",")] if a.hotwords else None
    rows = []
    t = time.time()
    for i, (s, e) in enumerate(segs):
        r = asr.generate(audio[s:e], language=lang, hotwords=hot)
        text = (r.text or "").strip()
        if text:
            rows.append(dict(start=round(s / SR, 2), end=round(e / SR, 2), text=text))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(segs)} đoạn, {time.time() - t:.0f} s", file=sys.stderr, flush=True)
    T["asr_s"] = time.time() - t
    if diar:
        label_speakers(rows, diar)
    stats = dict(audio=os.path.basename(a.audio), audio_s=round(dur, 1), segments=len(segs), non_empty=len(rows),
                 speech_s=round(sum(e - s for s, e in segs) / SR, 1), peak_mem_gb=round(mx.get_peak_memory() / 1e9, 2),
                 **{k: round(v, 1) for k, v in T.items()})
    if diar:
        stats.update(speakers=len({r["speaker"] for r in rows}), split_by_speaker=len(segs) - n_before)
    stats["total_s"] = round(T["decode_s"] + T["vad_s"] + T.get("diar_s", 0) + T["asr_s"], 1)
    stats["x_realtime"] = round(dur / stats["total_s"], 1)

    json.dump(dict(stats=stats, segments=rows, diarization=diar), open(f"{out}/transcript.json", "w"), ensure_ascii=False, indent=1)
    with open(f"{out}/transcript.srt", "w") as f:
        for i, r in enumerate(rows, 1):
            who = f"[{r['speaker']}] " if "speaker" in r else ""
            f.write(f"{i}\n{fmt(r['start'], True)} --> {fmt(r['end'], True)}\n{who}{r['text']}\n\n")
    with open(f"{out}/transcript.txt", "w") as f:
        prev = None
        for r in rows:
            if "speaker" not in r:
                f.write(f"[{fmt(r['start'])}] {r['text']}\n")
            elif r["speaker"] != prev:  # gộp các câu liên tiếp của một người thành một lượt nói
                f.write(f"{'' if prev is None else chr(10)}[{fmt(r['start'])}] {r['speaker']}:\n  {r['text']}\n")
                prev = r["speaker"]
            else:
                f.write(f"  {r['text']}\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
