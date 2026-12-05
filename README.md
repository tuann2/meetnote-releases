# MeetNote: bộ cài và hướng dẫn chạy

MeetNote là app ghi chú cuộc họp cho macOS. App ghi mic và âm thanh hệ thống, chép lời (tiếng Việt là chính, có lẫn tiếng Anh), tách người nói, rồi tóm tắt thành biên bản. Chép lời và tóm tắt đều chạy trên máy của bạn qua máy chủ local ở `127.0.0.1`; app không gửi âm thanh hay nội dung cuộc họp lên cloud.

Repo này chỉ chứa bộ cài, tài liệu và worker chép lời `mt-asr`. Mã nguồn app không nằm ở đây.

MeetNote là bản fork của [Humla](https://github.com/michaelwilhelmsen/humla) v0.83.0 (giấy phép MIT). MeetNote không liên kết với dự án Humla và không được dự án đó bảo trợ. Xem [NOTICE](NOTICE) và [LICENSE](LICENSE).

## Yêu cầu

- Mac chip Apple Silicon (M1 trở lên). Bộ cài hiện chỉ có bản `aarch64`, không chạy trên Mac Intel.
- macOS 13 trở lên.
- RAM: nên có từ 16 GB. Worker chép lời dùng khoảng 4 GB khi đã nạp model, model tóm tắt cần thêm vài GB.
- Dung lượng trống: khoảng 10 GB cho các model tải về lần đầu.
- Để dựng worker chép lời: [Homebrew](https://brew.sh), Python 3.12 và `ffmpeg`.

## Tổng quan

MeetNote cần hai thành phần chạy cùng:

| Thành phần | Việc | Địa chỉ |
|---|---|---|
| App MeetNote (file `.dmg`) | Ghi âm, tách người nói, giao diện, tóm tắt | |
| Worker `mt-asr` (thư mục [`mt-asr/`](mt-asr)) | Chép lời bằng Qwen3-ASR-1.7B | `127.0.0.1:8790` |
| Model tóm tắt | Tải trong app ở Settings → Models, app tự chạy | `127.0.0.1` |

Bạn cần cài app (bước 1), dựng worker (bước 2), rồi tải model tóm tắt trong app (bước 3).

## Bước 1: Cài app

1. Vào trang [Releases](../../releases), tải `MeetNote_0.4.0_aarch64.dmg`.
2. Kiểm tra mã băm (không bắt buộc nhưng nên làm):

   ```bash
   shasum -a 256 ~/Downloads/MeetNote_0.4.0_aarch64.dmg
   ```

   Kết quả phải khớp với dòng trong file `SHA256SUMS.txt` của bản release.
3. Mở file `.dmg`, kéo **MeetNote** vào thư mục **Applications**.
4. Mở app lần đầu. Bộ cài chỉ được ký ad-hoc, chưa được Apple notarize, nên macOS sẽ chặn với thông báo kiểu "không thể kiểm tra nhà phát triển". Mở bằng một trong hai cách:
   - Vào **System Settings → Privacy & Security**, kéo xuống mục Security, bấm **Open Anyway** cạnh dòng nhắc MeetNote, rồi xác nhận.
   - Hoặc chạy lệnh dưới trong Terminal, sau đó mở app như bình thường:

     ```bash
     xattr -dr com.apple.quarantine /Applications/MeetNote.app
     ```

   Chỉ làm vậy khi bạn đã tải file từ trang Releases của repo này và mã băm khớp.
5. Cấp quyền khi app hỏi: **Microphone** và **System Audio Recording** (hoặc **Screen Recording** trên macOS cũ hơn) để ghi được tiếng người ở đầu bên kia cuộc họp.

## Bước 2: Dựng worker chép lời mt-asr

Worker là một máy chủ Python nhỏ chỉ nghe `127.0.0.1:8790`, dùng [MLX](https://github.com/ml-explore/mlx) để chạy model trên GPU của Mac.

1. Cài công cụ cần thiết:

   ```bash
   brew install python@3.12 ffmpeg git
   ```

2. Tải repo này và tạo môi trường Python cho worker:

   ```bash
   git clone https://github.com/tuann2/meetnote-releases.git
   ```

   ```bash
   cd meetnote-releases/mt-asr && ./setup.sh
   ```

3. Chạy worker:

   ```bash
   ./run.sh --warmup --default-language vi --idle-release 900
   ```

   Lần chạy đầu, worker tải các model sau từ HuggingFace (vài GB, chỉ tải một lần): `mlx-community/silero-vad`, `mlx-community/Qwen3-ASR-1.7B-8bit` và `mlx-community/Nemotron-3-Diarization`. Khi log báo đang nghe `http://127.0.0.1:8790` là xong.

4. Giữ cửa sổ Terminal đó mở trong lúc dùng MeetNote. Tắt worker bằng `Ctrl+C`.

Lần đầu chạy, worker tạo một token ngẫu nhiên ở `~/.config/mt-asr/token` (quyền 600). MeetNote tự đọc file này khi gọi tới cổng 8790, nên bạn không cần nhập API key.

Thử worker có chạy không:

```bash
curl -s http://127.0.0.1:8790/health
```

Kết quả đúng là `{"status":"ok"}`. Chi tiết tham số và API: [mt-asr/README.md](mt-asr/README.md).

## Bước 3: Tải model tóm tắt

1. Mở MeetNote, vào **Settings → Models** (giao diện tiếng Việt: **Cài đặt → Mô hình**). Máy 16 GB RAM có thể chọn model 9B thay cho E2B.
2. Tải **Gemma SEA-LION v5 E2B**, rồi bấm **Use for summaries**. App tự chạy model này, chỉ nghe trên `127.0.0.1`.

Model chỉ được tải khi bạn bấm Download. Nếu bạn đã có máy chủ LLM riêng tương thích OpenAI (vd. `llama-server`, Ollama), chọn **Use my own server** trong **Settings → Summaries** (**Tóm tắt**) và nhập địa chỉ của nó.

## Bước 4: Ghi cuộc họp đầu tiên

1. Kiểm tra cấu hình mặc định trong **Settings → Transcription** (**Chép lời**): STT trỏ tới `http://127.0.0.1:8790/v1`, model `mt-asr-qwen3-1.7b`, ngôn ngữ `vi`. Cài mới đã có sẵn các giá trị này.
2. Tạo ghi chú mới, bấm **Record**. App hỏi bạn đã thông báo cho người tham dự rằng cuộc họp được ghi âm chưa; phải xác nhận thì app mới ghi.
3. Gõ ghi chú trong lúc họp nếu muốn. Lời chép hiện dần khi từng đoạn âm thanh được xử lý.
4. Bấm **Stop**. App tách người nói (lần đầu sẽ đề nghị tải model tách người nói), rồi bạn bấm **Summarize** để có biên bản.

Mặc định app không giữ file âm thanh sau khi xử lý. Muốn giữ để nghe lại hoặc tách người nói lại, bật **Keep recorded audio** (**Giữ bản ghi âm**) trong Settings → Recording (**Ghi âm**). Mỗi nguồn tốn khoảng 2 MB mỗi phút.

## Lưu biên bản vào SharePoint/OneDrive (tuỳ chọn)

App không đăng nhập Microsoft. App chỉ ghi file vào một thư mục đã được OneDrive đồng bộ, việc đẩy lên cloud do OneDrive lo.

1. Đồng bộ thư viện SharePoint về máy bằng OneDrive (nút **Sync** hoặc **Add shortcut to My files**).
2. Trong app: **Settings → Recording** (**Ghi âm**) → **Thư mục SharePoint** → **Chọn thư mục…**
3. Mở một ghi chú, menu **⋯ → Lưu lên SharePoint**. Mỗi cuộc họp thành một thư mục:

```
<thư mục>/<YYYY>/<YYYY-MM-DD HHmm> <tiêu đề>/
  bien-ban.md    transcript.md    meta.json
  audio.m4a      (chỉ khi bật "Giữ bản ghi âm")
```

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| macOS báo app bị hỏng hoặc không mở được | Làm lại bước 1.4 (Open Anyway hoặc `xattr`) |
| Ghi xong nhưng không có lời chép | Worker chưa chạy hoặc chưa nạp xong model. Kiểm tra `curl -s http://127.0.0.1:8790/health` và log trong Terminal của worker |
| Worker báo lỗi `401` | Token của app và worker lệch nhau. Xoá `~/.config/mt-asr/token`, chạy lại worker, rồi mở lại app |
| Không nghe được tiếng người ở đầu bên kia | Cấp quyền System Audio Recording (hoặc Screen Recording) trong System Settings → Privacy & Security, rồi mở lại app |
| `setup.sh` báo thiếu `ffmpeg` | `brew install ffmpeg` |
| Máy chậm hoặc thiếu RAM | Worker tự nhả model sau `--idle-release` giây không dùng. Giảm giá trị này, hoặc tắt worker khi không họp |

## Dữ liệu được lưu ở đâu

- Ghi chú, lời chép, cài đặt: `~/Library/Application Support/vn.io.nt0.meetnote/`
- Model tách người nói: `~/Library/Application Support/FluidAudio/Models/`
- Model của worker: thư mục cache của HuggingFace (`~/.cache/huggingface/`)
- Token của worker: `~/.config/mt-asr/token`

Gỡ app: xoá `/Applications/MeetNote.app` và các thư mục trên nếu không còn cần dữ liệu.

## Giấy phép

- App MeetNote dựa trên Humla, giấy phép MIT: xem [LICENSE](LICENSE) và [NOTICE](NOTICE). Bộ cài có kèm các thành phần bên thứ ba (llama.cpp, ggml, FluidAudio, Tauri, …), mỗi thành phần theo giấy phép của dự án đó.
- Worker `mt-asr`: giấy phép MIT, xem [mt-asr/LICENSE](mt-asr/LICENSE).
- Các model tải về (Qwen3-ASR, Silero VAD, Nemotron-3-Diarization, Gemma SEA-LION) theo giấy phép riêng ghi trên trang HuggingFace của từng model. Hãy đọc trước khi dùng cho mục đích thương mại.

Phần mềm được cung cấp nguyên trạng, không kèm bảo đảm. Bạn tự chịu trách nhiệm xin phép người tham dự trước khi ghi âm cuộc họp.
