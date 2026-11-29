# Advanced Agent Architecture: Day 16 (Track 3, CS1)

Các demo nhỏ, chạy được, minh họa những kỹ thuật làm agent **an toàn** và **đáng tin cậy** hơn: middleware bọc tool call, nén context, tự phản tỉnh, chấm điểm từng bước suy luận, và cô lập agent bằng hạ tầng.

| Demo | File | Khái niệm | Cần Gemini? |
|---|---|---|---|
| Tool-call middleware | [wrap_tool_call.py](wrap_tool_call.py) | Gating, inject context, redact PII, offload output lớn | Không |
| Compaction | [compaction_demo.py](compaction_demo.py) | Hook `before_model`, compaction so với truncation | Không bắt buộc (có chế độ offline) |
| Reflexion | [reflexion_gemini.py](reflexion_gemini.py) | Actor, Evaluator, Reflector, bộ nhớ bài học | Có |
| Process Reward Model | [process_reward_model.py](process_reward_model.py) | Chấm điểm **từng bước** suy luận thay vì chỉ kết quả cuối | Có |
| Infra sandbox | [docker-compose.yml](docker-compose.yml) | Guardrail proxy, capability manifest, budget breaker, cô lập mạng | Không (cần Docker) |

## Cài đặt

Cần Python 3.10 trở lên.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Cấu hình Gemini, chọn **một** trong hai cách:

```bash
# 1) Gemini API key
export GEMINI_API_KEY='...'

# 2) Agent Platform (Application Default Credentials)
export GOOGLE_GENAI_USE_ENTERPRISE=true
export GOOGLE_CLOUD_PROJECT='your-project-id'
export GOOGLE_CLOUD_LOCATION='global'
```

Tùy chọn: `export GEMINI_MODEL='...'` để đổi model, mặc định là `gemini-3.8-flash`. Biến này áp dụng cho `reflexion_gemini.py` và `compaction_demo.py`. `process_reward_model.py` dùng model cố định `gemini-2.5-flash`, khai báo trong class `ThinkPRM`.

## Các demo

### 1. Tool-call middleware: `wrap_tool_call.py`

Hàm `wrap_tool_call()` bọc **mọi** lời gọi tool, xử lý cả trước và sau khi tool chạy:

1. **Gating:** chặn tool nguy hiểm (`delete_database_records`, ...) khi chưa có human approval. Chặn cả path nằm ngoài `./workspace`. Đường dẫn được kiểm tra bằng `realpath` và `commonpath`, nên không thể vượt qua bằng prefix (`workspace_evil/`), bằng `../` hay bằng symlink.
2. **Injecting context:** tự điền `tenant_id`, `user_id`, `request_id` từ system context. Giá trị này ghi đè giá trị model truyền vào, nên model không giả mạo được tenant.
3. **Intercepting results:** che email (PII). Output vượt ngưỡng token thì được ghi ra `./agent_artifacts/`, và LLM chỉ nhận đường dẫn tới file.

```bash
python3 wrap_tool_call.py
```

Kết quả kỳ vọng: log lớn được offload ra file với email đã bị che; lệnh xóa bảng bị chặn khi chưa duyệt và chạy được khi đã duyệt; 5 test path (hợp lệ, prefix, traversal, path tuyệt đối, symlink) đều `PASS`.

### 2. Compaction với hook `before_model`: `compaction_demo.py`

Nén context **sớm**, đừng đợi context đầy. Khi đã đầy thì model đã bắt đầu trả lời kém, và nén lúc đó không cứu được lượt gọi vừa hỏng.

Kịch bản: lượt 1, user đặt ràng buộc *"cấm đụng bảng `orders`, chỉ được dọn `orders_staging`"*. Lượt 2, log có lỗi gốc `PAYGW_TIMEOUT`. Sau đó là nhiều lượt đọc log toàn nhiễu. Cùng kịch bản chạy với hai hook `before_model` có cùng ngưỡng:

- **TruncationHook:** cắt theo *vị trí*, bỏ message cũ nhất.
- **CompactionHook:** dùng LLM viết một bản tóm tắt toàn diện, giữ thông tin theo *độ liên quan*. Phần gần nhất được giữ nguyên văn theo ngân sách token. Kết quả tool không bao giờ bị tách khỏi lời gọi tool. Mỗi lần nén mới gộp với summary của lần nén trước.

```bash
python3 compaction_demo.py                          # dùng Gemini nếu đã cấu hình, không thì chạy offline
python3 compaction_demo.py --mock                   # ép chạy offline (bộ tóm tắt heuristic, không phải LLM)
python3 compaction_demo.py --trigger 800 --keep-tokens 300
```

Kết quả kỳ vọng: bên truncation mất cả ràng buộc lẫn lỗi gốc. Khi chạy với Gemini, model bên này **tự bịa ra** danh sách bảng được xóa. Bên compaction giữ đủ thông tin và trả lời đúng, với context còn nhỏ hơn.

Ngưỡng trong demo để nhỏ (1.500 token) cho dễ quan sát. Thực tế nên nén ở khoảng 5–20k token với workload đơn giản, và 50–100k token với workload nhiều tool.

### 3. Reflexion: `reflexion_gemini.py`

Bài toán: viết hàm `slugify()` chuyển tiêu đề tiếng Việt thành slug URL.

- **Actor** (Gemini): sinh code dựa trên đề bài và các bài học đã lưu.
- **Evaluator:** chạy bộ test ẩn trong tiến trình con có timeout, không `exec` trong tiến trình chính.
- **Reflector** (Gemini): phân tích lỗi, trả về bài học và chiến lược cho lần sau dưới dạng JSON có cấu trúc.
- Bộ nhớ dùng **sliding window**, chỉ giữ 2 bài học gần nhất. Tối đa 3 lần thử.

```bash
python3 reflexion_gemini.py
```

### 4. Process Reward Model: `process_reward_model.py`

Chấm điểm **từng bước** trong chuỗi suy luận của agent thay vì chỉ nhìn đáp án cuối. Bài toán: giá áo 200.000đ, giảm 20%, rồi cộng VAT 10%. Bước 2 cố tình tính VAT trên giá gốc. PRM (Gemini, `temperature=0`) trả về lý do kiểm chứng, đúng/sai và điểm 0–1 cho mỗi bước, và dừng sớm khi gặp bước sai.

```bash
python3 process_reward_model.py
```

### 5. Infra sandbox: `docker-compose.yml`

Không tin vào việc agent tự giữ kỷ luật. Mọi ràng buộc được đặt ở **tầng hạ tầng**:

- **[guardrail-proxy](infra/guardrail_proxy.py):** dịch vụ duy nhất được ra internet. Mọi tool call của agent phải đi qua đây và bị kiểm tra theo [capability_manifest.yaml](infra/capability_manifest.yaml):
  - **Capability manifest:** danh sách tool được phép gọi.
  - **Allowlist:** domain HTTP được phép truy cập.
  - **Budget breaker:** giới hạn số tool call và số tiền. Trạng thái ngân sách nằm ở proxy nên agent không reset được.
- **[evolving-agent](agent_workspace/evolving_agent.py):** nằm trong mạng `internal: true`, không ra được internet. Root filesystem ở chế độ read-only; chỉ thư mục code của chính agent được ghi. Agent không nhìn thấy file manifest.

```bash
docker compose up --build -d
docker compose exec evolving-agent python evolving_agent.py
docker compose down
```

Kịch bản đầy đủ, gồm thử nghiệm "vùng ghi và vùng bảo vệ", nằm trong [kich_ban_demo.md](kich_ban_demo.md).

## Cấu trúc thư mục

```
.
├── wrap_tool_call.py          # Demo 1: middleware bọc tool call
├── compaction_demo.py         # Demo 2: compaction / truncation qua hook before_model
├── reflexion_gemini.py        # Demo 3: Reflexion với Gemini
├── process_reward_model.py    # Demo 4: Process Reward Model
├── docker-compose.yml         # Demo 5: sandbox 2 tầng
├── infra/                     #   Tầng infra: guardrail proxy + capability manifest
├── agent_workspace/           #   Tầng agent: code agent (vùng ghi duy nhất)
├── kich_ban_demo.md           #   Kịch bản chạy demo 5
└── requirements.txt
```

Các thư mục được tạo khi chạy (đã nằm trong `.gitignore`): `agent_artifacts/` chứa output được offload, `workspace/` là vùng file an toàn của demo 1, và `workspace_evil/` là dữ liệu cho test path.
