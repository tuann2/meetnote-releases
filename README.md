# MeetNote: bộ cài và hướng dẫn chạy

MeetNote là app ghi chú cuộc họp cho macOS. App ghi mic và âm thanh hệ thống, chép lời (tiếng Việt, tiếng Anh và song ngữ Việt–Anh), tách người nói, rồi tóm tắt thành biên bản. Chép lời và tóm tắt đều chạy trên máy của bạn trên địa chỉ `127.0.0.1`; app không gửi âm thanh hay nội dung cuộc họp lên cloud.

Repo này chỉ chứa bộ cài, tài liệu và (tuỳ chọn) worker chép lời `mt-asr`. Mã nguồn app không nằm ở đây.

MeetNote là bản fork của [Humla](https://github.com/michaelwilhelmsen/humla) v0.83.0 (giấy phép MIT). MeetNote không liên kết với dự án Humla và không được dự án đó bảo trợ. Xem [NOTICE](NOTICE) và [LICENSE](LICENSE).

## Yêu cầu

- Mac chip Apple Silicon (M1 trở lên). Bộ cài hiện chỉ có bản `aarch64`, không chạy trên Mac Intel.
- macOS 13 trở lên.
- RAM: tối thiểu 8 GB (nên có 16 GB nếu dùng model tóm tắt 9B).
- Dung lượng trống: khoảng 6–8 GB cho các model tải về lần đầu (1,4 GB model chép lời + 3,4 GB model tóm tắt mặc định + model tách người nói).
- **Không cần cài Python, Homebrew hay máy chủ ngoài** — từ bản `0.5.0`, cả chép lời lẫn tóm tắt đều chạy trực tiếp bên trong `MeetNote.app`.

## Tổng quan

Mọi thành phần chạy cục bộ ngay trong app:

| Thành phần | Model mặc định | Cách chạy |
|---|---|---|
| Chép lời (STT) | **Cohere Transcribe 2.0 (`Q4_K_M`, 1,4 GB)** | Tải trong **Settings → Models**, app tự bật khi ghi âm (~250 MB RAM) và tự tắt sau 15 phút rảnh |
| Tóm tắt, Clean & Chat (LLM) | **Gemma SEA-LION v5 E2B (`Q4_K_M`, 3,4 GB)** *(hoặc 9B cho máy ≥ 16 GB)* | Tải trong **Settings → Models**, app tự bật khi tóm tắt và tự tắt sau 5 phút rảnh |
| Tách người nói | **Nemotron 3** *(hoặc Community-1)* | Tải trong **Settings → Models**, chạy trên Apple Neural Engine |
| Phụ đề tiếng Anh trực tiếp *(tuỳ chọn)* | **Nemotron Streaming EN 0.6B** | Bật bằng `⌘⇧C` (`/captions`), cấu hình trong **Settings → Live Captions** |

## Bước 1: Cài app

1. Vào trang [Releases](../../releases), tải `MeetNote_0.5.0_aarch64.dmg`.
2. Kiểm tra mã băm (không bắt buộc nhưng nên làm):

   ```bash
   shasum -a 256 ~/Downloads/MeetNote_0.5.0_aarch64.dmg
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

## Bước 2: Tải model chép lời và tóm tắt trong app

Model chỉ được tải từ HuggingFace **khi bạn bấm Download** (mọi file đều ghim commit và kiểm tra SHA-256). Sau khi tải xong, app chạy hoàn toàn offline.

1. Mở MeetNote, vào **Settings → Models** (giao diện tiếng Việt: **Cài đặt → Mô hình**).
2. Nhóm **Speech-to-Text** (**Chép lời**):
   - Tải **Cohere Transcribe 2.0 (Q4_K_M)** (`1,4 GB`, khuyên dùng — hỗ trợ tiếng Việt, tiếng Anh, song ngữ kỹ thuật và word timestamps 10 ms), hoặc bản nhẹ **Cohere Transcribe 2.0 Nano (Q4_K_M)** (`335 MB`).
   - Tải xong bấm **Use for transcription** (**Dùng để chép lời**).
3. Nhóm **Summaries & Chat** (**Tóm tắt & Trò chuyện**):
   - Tải **Gemma SEA-LION v5 E2B** (`3,4 GB`, mặc định), hoặc **Qwen SEA-LION v5 9B** (`5,8 GB`, khuyên dùng cho máy từ 16 GB RAM).
   - Tải xong bấm **Use for summaries** (**Dùng để tóm tắt**).

## Bước 3: Ghi cuộc họp đầu tiên

1. Tạo ghi chú mới, bấm **Record**. App hỏi bạn đã thông báo cho người tham dự rằng cuộc họp được ghi âm chưa; phải xác nhận thì app mới ghi.
2. Gõ ghi chú trong lúc họp nếu muốn. Lời chép hiện dần khi từng đoạn âm thanh được xử lý.
3. Bấm **Stop**. App tách người nói (lần đầu sẽ đề nghị tải model tách người nói), rồi bạn bấm **Summarize** để có biên bản.

Mặc định app không giữ file âm thanh sau khi xử lý. Muốn giữ để nghe lại hoặc tách người nói lại, bật **Keep recorded audio** (**Giữ bản ghi âm**) trong **Settings → Recording** (**Ghi âm**). Mỗi nguồn tốn khoảng 2 MB mỗi phút.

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

## Dùng máy chủ chép lời hoặc tóm tắt riêng (tuỳ chọn nâng cao)

Nếu bạn muốn tự chạy máy chủ cục bộ tương thích OpenAI thay cho engine tích hợp sẵn:

- **Chép lời (STT):** vào **Settings → Transcription** (**Chép lời**) → bấm **Use my own server** (**Dùng máy chủ riêng**) và nhập địa chỉ endpoint (mặc định `http://127.0.0.1:8790/v1`). Có thể dựng worker `mt-asr` trong thư mục [`mt-asr/`](mt-asr) của repo này (xem [mt-asr/README.md](mt-asr/README.md)).
- **Tóm tắt (LLM):** vào **Settings → Summaries** (**Tóm tắt**) → bấm **Use my own server** và nhập địa chỉ `llama-server` hoặc Ollama của bạn.

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| macOS báo app bị hỏng hoặc không mở được | Làm lại bước 1.4 (Open Anyway hoặc `xattr`) |
| Ghi xong nhưng không có lời chép | Vào **Settings → Models** kiểm tra **Cohere Transcribe 2.0 (Q4_K_M)** đã tải xong và bấm **Use for transcription** |
| Không tóm tắt được | Vào **Settings → Models** kiểm tra **Gemma SEA-LION v5 E2B** (hoặc **9B**) đã tải xong và bấm **Use for summaries** |
| Không nghe được tiếng người ở đầu bên kia | Cấp quyền **System Audio Recording** (hoặc **Screen Recording**) trong System Settings → Privacy & Security, rồi mở lại app |
| Máy chậm hoặc thiếu RAM khi dùng song song nhiều app | Engine tóm tắt tự tắt sau 5 phút rảnh và engine chép lời tự tắt sau 15 phút rảnh; bạn cũng có thể dùng bản **Cohere Transcribe 2.0 Nano** (`335 MB`) và **SEA-LION E2B** |

## Dữ liệu được lưu ở đâu

- Ghi chú, lời chép, cài đặt: `~/Library/Application Support/vn.io.nt0.meetnote/`
- Model tải trong app (STT & LLM): `~/Library/Application Support/vn.io.nt0.meetnote/models/`
- Model tách người nói: `~/Library/Application Support/FluidAudio/Models/`
- Nếu dùng worker `mt-asr` tuỳ chọn: token ở `~/.config/mt-asr/token`, cache ở `~/.cache/huggingface/`

Gỡ app: xoá `/Applications/MeetNote.app` và các thư mục trên nếu không còn cần dữ liệu.

## Giấy phép

- App MeetNote dựa trên Humla, giấy phép MIT: xem [LICENSE](LICENSE) và [NOTICE](NOTICE). Bộ cài có kèm các thành phần bên thứ ba (`transcribe.cpp`, `llama.cpp`, `ggml`, `FluidAudio`, `Tauri`, …), mỗi thành phần theo giấy phép của dự án đó.
- Worker `mt-asr` (tuỳ chọn): giấy phép MIT, xem [mt-asr/LICENSE](mt-asr/LICENSE).
- Các model tải về (Cohere Transcribe 2.0 — Apache 2.0, Gemma/Qwen SEA-LION — MIT, Nemotron-3-Diarization, …) theo giấy phép riêng ghi trên trang HuggingFace của từng model. Hãy đọc trước khi dùng cho mục đích thương mại.

Phần mềm được cung cấp nguyên trạng, không kèm bảo đảm. Bạn tự chịu trách nhiệm xin phép người tham dự trước khi ghi âm cuộc họp.
