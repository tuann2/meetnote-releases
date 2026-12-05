# mt-asr: worker chép lời chạy trên máy

Worker STT cho MeetNote. Pipeline: Silero VAD cắt câu → (Nemotron-3-Diarization nếu cần tách người nói) → Qwen3-ASR-1.7B 8-bit, chạy bằng [mlx-audio](https://github.com/Blaizzy/mlx-audio) trên Apple Silicon. API tương thích một phần với OpenAI.

## Cài và chạy

Cần Python 3.12 và `ffmpeg` (`brew install python@3.12 ffmpeg`).

```bash
./setup.sh
```

```bash
./run.sh --warmup --default-language vi --idle-release 900
```

`setup.sh` tạo môi trường ảo ở `mt-asr/.venv` và cài đúng phiên bản thư viện trong `requirements.txt`. Lần đầu nạp model, mlx-audio tải model từ HuggingFace về cache (`~/.cache/huggingface/`).

## Tham số chính

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `--port` | `8790` | MeetNote mặc định gọi cổng này |
| `--host` | `127.0.0.1` | Chỉ chấp nhận địa chỉ loopback; host khác thì worker không khởi động |
| `--warmup` | tắt | Nạp model ngay khi khởi động |
| `--default-language` | `vi` | Ngôn ngữ khi client không gửi `language`; `auto` để model tự nhận |
| `--idle-release` | `600` | Số giây rảnh trước khi nhả model, trả lại khoảng 4 GB RAM |
| `--max-upload-mb` | `200` | Giới hạn kích thước file gửi lên |
| `--allow-origin` | không có | Origin được phép; request có header `Origin` khác bị từ chối |
| `--no-anti-translate` | tắt | Tắt prompt giữ nguyên ngôn ngữ nói (xem dưới) |

Chạy `./run.sh --help` để xem đủ tham số. Backend `gguf` (transcribe.cpp) chỉ dùng khi bạn tự build `libtranscribe.dylib` và có file model `.gguf`; người dùng thông thường để mặc định `mlx`.

## Bảo mật

- **Token:** lấy từ biến môi trường `MT_ASR_TOKEN`. Không có thì worker đọc hoặc tự tạo `~/.config/mt-asr/token` (quyền 600). Client gửi `Authorization: Bearer <token>`. MeetNote tự đọc file này khi gọi tới cổng 8790.
- **Không ghi audio ra đĩa:** worker giải mã bằng ffmpeg qua pipe; file gửi lên chỉ nằm trong RAM.
- **Không bật CORS.**

## Giữ nguyên ngôn ngữ nói

Khi client ép ngôn ngữ (ví dụ `language=vi`), Qwen3-ASR hay dịch câu tiếng Anh sang tiếng Việt. Worker vì vậy gửi kèm một prompt yêu cầu chép đúng ngôn ngữ đang nói. Đo ngày 29/11/2026: WER trên 100 câu FLEURS tiếng Việt tăng từ 6,41% lên 6,69%; trong 120 giây audio tiếng Anh, số ký tự tiếng Việt lẫn vào giảm từ 94 xuống 0.

## API

| Endpoint | Ghi chú |
|---|---|
| `GET /health` | Không cần token, trả `{"status":"ok"}` |
| `GET /v1/models`, `GET /v1/status` | Trạng thái nạp model, thời gian rảnh |
| `POST /v1/warmup?diarize=true` | Nạp model trước |
| `POST /v1/audio/transcriptions` | Multipart, tham số bên dưới |

| Trường | Giá trị |
|---|---|
| `file` | Bắt buộc. Mọi định dạng ffmpeg đọc được |
| `model` | Bỏ qua |
| `language` | `vi`, `en`, `auto`, hoặc tên kiểu Qwen như `Vietnamese` |
| `response_format` | `json`, `text`, `srt`, `vtt`, `verbose_json`, `diarized_json` |
| `diarize` | `true` để có trường `speaker` |
| `hotwords` | `a,b,c` |

```bash
TOKEN=$(cat ~/.config/mt-asr/token)
curl -s http://127.0.0.1:8790/v1/audio/transcriptions -H "Authorization: Bearer $TOKEN" \
  -F file=@clip.wav -F model=whisper-1 -F language=vi -F response_format=verbose_json
```

## Giấy phép

Mã worker: MIT ([LICENSE](LICENSE)). Các model (Silero VAD, Qwen3-ASR-1.7B, Nemotron-3-Diarization) theo giấy phép ghi trên trang HuggingFace của từng model.
