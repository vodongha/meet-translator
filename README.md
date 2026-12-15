# Phiên dịch họp (EN → VI)

Ứng dụng Windows dạng cửa sổ nổi, luôn nằm trên cùng. App nghe cuộc họp tiếng Anh
(Teams, Zoom, Google Meet…) và hiện từng câu tiếng Anh kèm bản dịch tiếng Việt theo thời gian
thực. App nghe trực tiếp âm thanh trên máy, nên **không cần thêm bot vào cuộc họp**.

- **NGƯỜI KHÁC**: những gì phát ra loa hoặc tai nghe, tức là người khác trong cuộc họp.
- **TÔI**: những gì bạn nói vào micro.

Mỗi câu đi qua ba giai đoạn trong cùng một ô:

| Giai đoạn | Hiển thị | Khi nào |
|---|---|---|
| Đang nói | Chữ tiếng Anh xám, nghiêng, có dấu "…" | khoảng 1 giây sau khi người nói bắt đầu |
| Dứt câu | Chữ tiếng Anh chính xác + **bản dịch nhanh** vàng nhạt, nghiêng | khoảng 0,5 giây sau khi dứt câu (có GPU Intel), 2–3 giây nếu chỉ dùng CPU |
| Claude dịch xong | **Bản dịch Claude** vàng sáng thay bản nhanh | khoảng 2 giây sau khi dứt câu (có GPU Intel), 3–4 giây nếu chỉ dùng CPU |

Các con số trên đo trong một cuộc họp thật trên laptop Intel Core Ultra 7 (GPU Arc), chưa tính
0,5 giây im lặng app chờ để biết câu đã dứt.

---

## 1. Yêu cầu

- **Windows 10 hoặc 11.**
- **Python 3.10 trở lên.** Tải ở [python.org](https://www.python.org/downloads/) và tích
  **"Add python.exe to PATH"** khi cài.
- **Claude Code CLI** đã đăng nhập bằng tài khoản Claude của bạn (xem bước 3). Không cần
  API key.
- **Nên dùng tai nghe** (xem [Xử lý sự cố](#5-xử-lý-sự-cố)).
- Khoảng **2,5 GB dung lượng trống** cho thư viện và các mô hình.
- **Nên có GPU Intel** (Arc hoặc Iris Xe, thường có trên laptop Intel đời mới): nhận dạng giọng
  nói nhanh gấp khoảng 4 lần. Không có thì app chạy trên CPU, chậm hơn.

## 2. Tải mã nguồn

```powershell
git clone https://github.com/vodongha/meet-translator.git
cd meet-translator
```

## 3. Cài đặt (chỉ làm một lần)

**Bước 1. Đăng nhập Claude Code CLI.** App dùng tài khoản Claude của bạn qua lệnh `claude`.
App Claude desktop đăng nhập riêng, nên CLI vẫn phải đăng nhập. Chạy lệnh dưới đây, rồi đăng
nhập trên trình duyệt:

```powershell
claude auth login
```

Kiểm tra lại: `claude auth status` phải báo `"loggedIn": true`.

**Bước 2. Mở app lần đầu.** Nháy đúp `run.bat`. Lần đầu:
- app tự tạo thư mục `.venv` và cài thư viện (vài phút);
- app tải mô hình nhận dạng giọng nói dự phòng cho CPU `distil-small.en` (khoảng 330 MB) và
  mô hình phụ đề tạm `base.en` (khoảng 140 MB) vào bộ nhớ đệm HuggingFace. Trong lúc này,
  dòng trạng thái báo "Đang tải mô hình…".

Đóng app sau khi nó báo "Đang nghe…".

**Bước 3. Tải mô hình GPU và mô hình dịch nhanh.** Nháy đúp `setup_models.bat`, hoặc chạy:

```powershell
.\setup_models.bat
```

Script làm hai việc:
- tải `models\whisper-small.en-fp16-ov` (khoảng 470 MB): Whisper cho GPU Intel (Arc / Iris Xe)
  qua OpenVINO. Mỗi câu chỉ mất khoảng 0,3–0,6 giây thay vì 1,5–2,5 giây trên CPU;
- tạo `models\opus-mt-en-vi` (khoảng 74 MB) cho bản dịch nhanh. Để chuyển đổi, nó tải tạm
  khoảng 1 GB (torch) rồi tự xoá sau khi xong, mất vài phút.

Bỏ qua bước này thì app vẫn chạy, chỉ chậm hơn: nhận dạng trên CPU và không có bản dịch nhanh.
Máy không có GPU Intel thì app tự dùng CPU.

**Bước 4 (tuỳ chọn). Tạo biểu tượng trên Desktop.** Chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\create_shortcut.ps1
```

Desktop sẽ có biểu tượng **"Phiên dịch họp"**. Nháy đúp là mở app, không hiện cửa sổ đen như
`run.bat`.

Các lần sau app mở trong vài giây.

## 4. Sử dụng

1. Mở cuộc họp như bình thường, rồi nháy đúp biểu tượng **"Phiên dịch họp"** trên Desktop
   (hoặc `run.bat`).
2. Cửa sổ "Phiên dịch họp" hiện lên. Khi dòng trạng thái dưới đáy báo
   **"Đang nghe loa và micro…"** là app đã sẵn sàng.
3. Các thao tác:

| Thao tác | Cách làm |
|---|---|
| Di chuyển cửa sổ | Kéo thanh tiêu đề |
| Đổi kích thước | Kéo góc dưới bên phải |
| Tạm dừng / tiếp tục nghe | Nút **⏸ Tạm dừng** / **▶ Tiếp tục** |
| Xoá các câu đã hiện | Nút **Xoá** |
| Thu nhỏ / đóng | Nút **—** / **✕** |
| Sao chép chữ | Bôi đen chữ trong ô rồi `Ctrl+C` |

Cửa sổ có biểu tượng trên taskbar: thu nhỏ bằng nút **—** rồi bấm biểu tượng đó để mở lại.
Bấm biểu tượng "Phiên dịch họp" trên Desktop khi app đang chạy cũng đưa cửa sổ ra màn hình đang
có chuột. Cửa sổ luôn nằm trên cùng. Cửa sổ đen của `run.bat` nháy lên rồi tắt là bình thường.

App nghe **loa và micro mặc định của Windows**. Nếu đổi tai nghe khi app đang chạy, đóng và mở
lại app.

## 5. Xử lý sự cố

Khi có lỗi, app ghi chi tiết vào `app.log` trong thư mục app. Gửi file này khi cần hỗ trợ.

Mỗi câu đã dịch, app ghi một dòng `TIMING` vào `app.log` cho biết độ trễ đến từ đâu (tính bằng giây, từ lúc dứt câu): `wait` chờ nhận dạng, `stt` thời gian nhận dạng, `en` lúc hiện chữ tiếng Anh, `draft` bản dịch nhanh, `vi1` chữ đầu tiên của Claude, `vi` Claude dịch xong, `backlog` số câu đang chờ.

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| Dưới câu hiện *"Claude Code chưa đăng nhập…"* | Chạy `claude auth login` (bước 1), rồi mở lại app |
| Dưới câu hiện *"Không tìm thấy lệnh 'claude'"* | Chưa cài Claude Code CLI, hoặc `claude` không có trong PATH |
| Có tiếng Anh nhưng chỉ có bản dịch nhạt, không có bản vàng sáng | Claude không dịch được câu đó. Rê chuột lên bản dịch để xem lý do |
| Mỗi câu hiện hai lần (một TÔI, một NGƯỜI KHÁC) | Bạn dùng loa ngoài nên micro thu lại tiếng loa. Dùng tai nghe, hoặc đặt `"capture_mic": false` |
| Không hiện gì khi người khác nói | Kiểm tra âm thanh có phát ra **thiết bị mặc định** của Windows không (Settings → Sound → Output) |
| Không hiện gì khi bạn nói | Kiểm tra micro mặc định (Settings → Sound → Input) và quyền micro cho ứng dụng desktop |
| Dòng trạng thái báo *"Không thu được… Đang thử lại…"* | Tai nghe vừa ngắt kết nối. App tự thử lại sau mỗi 3 giây |
| Mở app thì hiện *"Ứng dụng đang chạy rồi"* | App đã mở ở đâu đó (có thể bị cửa sổ khác che hoặc đang thu nhỏ). Bấm biểu tượng EN/VI trên taskbar để đưa cửa sổ ra. Mỗi lúc chỉ chạy được một app, vì hai app cùng nghe sẽ tranh nhau CPU |
| Chữ tiếng Anh chính thức đến chậm (`stt` trong dòng `TIMING` trên 1,5 giây) | Tìm dòng `Speech recognition:` trong `app.log`. Nếu ghi `CPU` thì app không dùng GPU: chạy `setup_models.bat` (bước 3); nếu đã chạy rồi, lỗi tải GPU nằm ngay phía trên dòng đó |
| App mở rồi tắt ngay | Xem `app.log`. Thử chạy `.venv\Scripts\python.exe app.py` trong terminal để thấy lỗi trực tiếp |
| Máy nóng hoặc chậm | Đặt `"live_captions": false`, hoặc dùng `"live_caption_model": "tiny.en"` |
| Bản dịch Claude đến chậm | Tăng `"claude_code_sessions"` lên 4, hoặc dùng `"translator": "api"` nếu có API key |

## 6. Tuỳ chỉnh

App tự tạo `config.json` ở lần chạy đầu. Sửa file rồi mở lại app để áp dụng.

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `translator` | `claude_code` | `claude_code`: dùng tài khoản Claude qua Claude Code CLI. `api`: gọi thẳng Claude API, cần biến môi trường `ANTHROPIC_API_KEY` |
| `claude_code_model` | `sonnet` | Mô hình khi dùng Claude Code. `sonnet` nhanh nhất: ở mức effort thấp nó dịch thẳng, còn `haiku` vẫn suy nghĩ trước nên chậm hơn khoảng 1,5 giây. `opus` dịch kỹ hơn nhưng chậm hơn |
| `claude_code_sessions` | `3` | Số phiên Claude Code dịch song song |
| `glossary` | `[]` | Tên người, sản phẩm, thuật ngữ hay gặp trong họp, ví dụ `["konfipay", "EBICS", "sprint review"]`. Whisper nghe đúng các từ này hơn, Claude giữ đúng chính tả |
| `claude_model` | `claude-opus-5-5` | Mô hình khi dùng `api`. `claude-haiku-5-5` nhanh và rẻ hơn |
| `claude_effort` | `low` | Mức suy nghĩ khi dùng `api`. `low` cho tốc độ |
| `target_language` | `Vietnamese` | Ngôn ngữ đích của bản dịch Claude. Bản dịch nhanh luôn là tiếng Việt |
| `local_draft` | `true` | Bật bản dịch nhanh trên máy |
| `local_model_dir` | `models/opus-mt-en-vi` | Thư mục mô hình dịch nhanh |
| `whisper_device` | `GPU` | Nơi chạy nhận dạng chính thức: `GPU` (Intel, qua OpenVINO) hoặc `CPU`. Nếu GPU không tải được, app tự chuyển sang CPU (lý do ghi trong `app.log`) |
| `whisper_gpu_model_dir` | `models/whisper-small.en-fp16-ov` | Mô hình OpenVINO cho GPU |
| `whisper_model` | `distil-small.en` | Mô hình khi chạy trên CPU. Chính xác như `small.en` nhưng nhanh gấp khoảng 2,5 lần. `base.en` nhanh hơn nữa nhưng kém hơn |
| `live_captions` | `true` | Hiện chữ khi đang nói (tốn thêm CPU) |
| `live_caption_model` | `base.en` | Mô hình cho chữ đang nói. `tiny.en` nhanh hơn |
| `capture_mic` | `true` | Thu cả micro của bạn |
| `silence_ms` | `500` | Khoảng lặng (ms) để chốt một câu |
| `soft_cut_seconds` | `4` | Sau chừng này giây nói liên tục, cắt câu ở chỗ ngập ngừng ngắn |
| `max_segment_seconds` | `8` | Câu dài quá mức này thì cắt |
| `font_size` | `15` | Cỡ chữ |
| `opacity` | `0.95` | Độ trong suốt cửa sổ (0–1) |

## 7. Cách hoạt động

```
loa (loopback) ─┐                    ┌─ base.en ─► chữ đang nói
                ├─► cắt câu (VAD) ───┤
micro ──────────┘                    └─ small.en (GPU) ─► chữ tiếng Anh ─┬─► opus-mt (máy) ─► bản dịch nhanh
                                                                         └─► Claude ─────────► bản dịch Claude
```

1. **Thu âm thanh** (`audio_capture.py`): thu đồng thời từ loa mặc định qua WASAPI loopback
   và từ micro mặc định.
2. **Cắt câu**: chốt câu khi gặp khoảng lặng 0,5 giây. Khi người nói liên tục, sau 4 giây app
   cắt ở chỗ ngập ngừng ngắn; tối đa 8 giây một câu.
3. **Nhận dạng giọng nói** (`pipeline.py`): khi người nói chưa dứt câu, mô hình nhỏ `base.en`
   (faster-whisper, CPU) cập nhật chữ sau mỗi khoảng 0,7 giây. Khi dứt câu, `small.en` chạy trên
   GPU Intel qua OpenVINO cho chữ chính xác hơn, trong khoảng 0,4 giây; không có GPU thì dùng
   `distil-small.en` trên CPU. Lúc còn câu chờ nhận dạng chính thức, app tạm bỏ qua phụ đề tạm
   để nhường CPU.
4. **Dịch nhanh**: mô hình opus-mt EN→VI chạy bằng CTranslate2 trên máy, trong khoảng 0,1 giây.
5. **Dịch bằng Claude**: mặc định qua 3 phiên `claude -p` (mô hình `sonnet`) chạy song song.
   Mỗi câu gửi kèm 5 câu vừa nói trước đó làm ngữ cảnh, và danh sách `glossary` nếu có. Bản
   dịch Claude thay bản dịch nhanh khi xong.

### Dữ liệu đi đâu

- **Âm thanh không rời khỏi máy.** Mọi bước nhận dạng giọng nói chạy offline.
- **Bản dịch nhanh** cũng chạy hoàn toàn trên máy.
- **Chỉ chữ tiếng Anh** được gửi lên Claude để dịch, qua tài khoản Claude của bạn (hoặc qua
  API key nếu dùng `api`). Lượt dùng tính vào hạn mức của tài khoản đó.

Khi dùng `api`, request có tham số `fallbacks: "default"`: nếu Claude từ chối một câu, API tự
chạy lại câu đó trên mô hình dự phòng. Muốn bỏ thì xoá `betas` và `fallbacks` trong
`pipeline.py`.

## 8. Giới hạn hiện tại

- Chỉ phân biệt "tôi" và "người khác", chưa tách từng người trong cuộc họp.
- Chỉ nhận dạng tiếng Anh.
- Bản dịch nhanh kém chính xác hơn Claude, nhất là với thuật ngữ chuyên môn. Nó chỉ để đọc
  tạm trong vài giây chờ bản Claude.
- Không tự theo khi đổi thiết bị âm thanh mặc định lúc app đang chạy.
