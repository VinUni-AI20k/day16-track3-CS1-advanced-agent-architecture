"""Reflexion với Gemini làm LLM cho Actor và Reflector.

Ví dụ: viết hàm slugify() biến tiêu đề bài viết tiếng Việt thành đường dẫn URL,
ví dụ "Xin chào Việt Nam!" -> "xin-chao-viet-nam".

- Actor: Gemini sinh code dựa trên task + bài học trong reflection_memory.
- Evaluator: chạy bộ test ẩn trong tiến trình con có timeout (không exec trong process chính).
- Reflector: Gemini phân tích lỗi và trả về bài học + chiến lược (JSON có cấu trúc).

Cấu hình (biến môi trường), chọn MỘT trong hai cách:
  1) Gemini API key:      export GEMINI_API_KEY='...'
  2) Agent Platform (ADC): export GOOGLE_GENAI_USE_ENTERPRISE=true
                           export GOOGLE_CLOUD_PROJECT='your-project-id'
                           export GOOGLE_CLOUD_LOCATION='global'
Tùy chọn: export GEMINI_MODEL='gemini-3.8-flash'
"""

import json
import os
import subprocess
import sys
import tempfile
from typing import List, TypedDict

from google import genai
from google.genai import types
from pydantic import BaseModel

# ==============================================================================
# 1. STATE & CẤU HÌNH
# ==============================================================================
class ReflexionState(TypedDict):
    task: str                          # Nhiệm vụ người dùng giao
    current_solution: str              # Code/kết quả hiện tại của Actor
    trajectory: List[str]              # Lịch sử các bước thực thi
    reflection_memory: List[str]       # Bộ nhớ lưu bài học kinh nghiệm
    attempt_count: int                 # Số lần thử
    success: bool                      # Đã đạt yêu cầu hay chưa?


REFLECT_PROMPT_TEMPLATE = """
Previous attempt failed because: {error}
Lesson: {lesson}
Next strategy: {strategy}
""".strip()

MAX_ATTEMPTS = 3
SLIDING_WINDOW_SIZE = 2      # Giữ tối đa 2 bài học gần nhất để tránh tràn context
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
TEST_TIMEOUT_SEC = 10

# Đề bài Actor nhìn thấy: chỉ có 1 ví dụ. Các trường hợp khó nằm trong bộ test ẩn.
TASK = (
    "Viết hàm Python slugify(title) chuyển tiêu đề bài viết tiếng Việt thành slug "
    "dùng trong đường dẫn URL. Ví dụ: slugify('Xin chào Việt Nam!') trả về 'xin-chao-viet-nam'. "
    "Slug chỉ gồm chữ thường a-z, chữ số 0-9 và dấu gạch ngang '-'. "
    "Chỉ dùng thư viện chuẩn của Python."
)


# Schema output có cấu trúc cho Gemini
class ActorOutput(BaseModel):
    code: str   # Toàn bộ mã nguồn Python, định nghĩa hàm slugify


class ReflectorOutput(BaseModel):
    lesson: str     # Bài học rút ra (nguyên nhân gốc)
    strategy: str   # Chiến lược cụ thể cho lần thử tiếp theo


def make_client() -> genai.Client:
    try:
        return genai.Client()  # Tự đọc cấu hình từ biến môi trường
    except Exception as e:
        sys.exit(
            f"Không khởi tạo được Gemini client: {e}\n"
            "Hãy đặt GEMINI_API_KEY, hoặc GOOGLE_GENAI_USE_ENTERPRISE=true + "
            "GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION (xem docstring đầu file)."
        )


def ask_gemini(client: genai.Client, system: str, prompt: str, schema: type[BaseModel]):
    """Gọi Gemini và parse kết quả JSON theo schema Pydantic."""
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),  # dict JSON Schema, không truyền class
        ),
    )
    return schema.model_validate_json(response.text)


# ==============================================================================
# 2. CÁC VAI TRÒ (Actor, Evaluator, Reflector)
# ==============================================================================
ACTOR_SYSTEM = (
    "Bạn là lập trình viên Python. Trả về mã nguồn hoàn chỉnh trong trường `code`, "
    "không kèm markdown fence, không kèm ví dụ chạy thử hay lệnh print."
)


def actor_node(client: genai.Client, state: ReflexionState) -> ReflexionState:
    """Actor (Gemini) sinh lời giải dựa trên task và các bài học từ reflection_memory."""
    attempt = state["attempt_count"] + 1
    state["attempt_count"] = attempt
    print(f"\n--- [LẦN THỬ {attempt}] ACTOR (Gemini) THỰC THI ---")

    prompt = f"Nhiệm vụ: {state['task']}"
    reflections = state["reflection_memory"]
    if reflections:
        print(">> Actor nhận kinh nghiệm từ các lần trước:")
        for r in reflections:
            print("   * " + r.replace("\n", "\n     "))
        prompt += (
            "\n\nLời giải trước của bạn:\n" + state["current_solution"]
            + "\n\nBài học từ các lần thử thất bại trước (BẮT BUỘC áp dụng):\n"
            + "\n\n".join(reflections)
        )

    out = ask_gemini(client, ACTOR_SYSTEM, prompt, ActorOutput)
    code = out.code.strip()
    if code.startswith("```"):  # Phòng hờ model vẫn bọc code trong fence
        code = code.split("\n", 1)[1].rsplit("```", 1)[0]

    state["current_solution"] = code
    state["trajectory"].append(f"Attempt {attempt}: Generated code solution.")
    return state


# Script chạy trong tiến trình con: nạp code của Actor rồi chạy từng test
_CHECK_SCRIPT = r"""
import json, sys
ns = {}
exec(open(sys.argv[1], encoding="utf-8").read(), ns)
f = ns.get("slugify")
if not callable(f):
    print(json.dumps(["Code không định nghĩa hàm slugify(title)."])); sys.exit()
fails = []
for title, expected, note in json.loads(sys.argv[2]):
    label = f"slugify({title!r})" + (f" [{note}]" if note else "")
    try:
        got = f(title)
    except Exception as e:
        fails.append(f"{label} ném lỗi {type(e).__name__}: {e}"); continue
    if got != expected:
        fails.append(f"{label} phải trả về {expected!r} nhưng trả về {got!r}")
print(json.dumps(fails, ensure_ascii=False))
"""

# Bộ test ẩn: (đầu vào, kết quả mong đợi, ghi chú hiển thị khi sai)
TEST_CASES = [
    ("Xin chào Việt Nam!", "xin-chao-viet-nam", ""),                # ví dụ có trong đề
    ("Café Phố Cổ", "cafe-pho-co", ""),
    ("Đà Nẵng mùa hè", "da-nang-mua-he", ""),                       # chữ Đ hoa
    ("Đường đến trường", "duong-den-truong", ""),                   # chữ đ thường
    ("  Nhiều    khoảng   trắng  ", "nhieu-khoang-trang", ""),      # khoảng trắng thừa
    ("Học Python_3.12 cơ bản", "hoc-python-3-12-co-ban", ""),       # dấu gạch dưới, dấu chấm
    ("Giá: 100.000đ!!!", "gia-100-000d", ""),                       # ký tự đặc biệt liên tiếp
    ("--- Tin nóng ---", "tin-nong", ""),                           # gạch ngang ở hai đầu
    ("Ha\u0300 No\u0323\u0302i", "ha-noi",                          # "Hà Nội" gõ trên macOS
     "dấu tiếng Việt ở dạng tổ hợp Unicode NFD"),
    ("", "", "chuỗi rỗng"),
    ("!!!", "", "chỉ có ký tự đặc biệt"),
]


def evaluator_node(state: ReflexionState) -> tuple[bool, str]:
    """Evaluator chạy bộ test ẩn và trả về pass/fail kèm danh sách test sai."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(state["current_solution"])
        code_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CHECK_SCRIPT, code_path,
             json.dumps(TEST_CASES, ensure_ascii=False)],
            capture_output=True, text=True, encoding="utf-8", timeout=TEST_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return False, f"Bộ test chạy quá {TEST_TIMEOUT_SEC} giây (có thể lặp vô hạn)."
    finally:
        os.unlink(code_path)

    if proc.returncode != 0:
        last = proc.stderr.strip().splitlines()[-1:] or ["(không có stderr)"]
        return False, f"Lỗi khi nạp/chạy code: {last[0]}"
    fails = json.loads(proc.stdout)
    if fails:
        return False, f"Sai {len(fails)}/{len(TEST_CASES)} test: " + "; ".join(fails)
    return True, f"Pass {len(TEST_CASES)}/{len(TEST_CASES)} test cases."


REFLECTOR_SYSTEM = (
    "Bạn là chuyên gia review code. Dựa vào lời giải thất bại và phản hồi từ bộ test, "
    "hãy xác định nguyên nhân gốc (lesson) và một chiến lược cụ thể, khả thi cho lần thử sau "
    "(strategy). Viết ngắn gọn bằng tiếng Việt, mỗi trường 1-2 câu."
)


def reflector_node(client: genai.Client, state: ReflexionState, error_feedback: str) -> ReflexionState:
    """Reflector (Gemini) phân tích lỗi, tạo bài học và đẩy vào bộ nhớ sliding window."""
    attempt = state["attempt_count"]
    print(f"\n--- [LẦN THỬ {attempt}] REFLECTOR (Gemini) PHẢN TỈNH ---")

    prompt = (
        f"Nhiệm vụ: {state['task']}\n\n"
        f"Lời giải thất bại:\n{state['current_solution']}\n\n"
        f"Phản hồi từ bộ test: {error_feedback}"
    )
    out = ask_gemini(client, REFLECTOR_SYSTEM, prompt, ReflectorOutput)

    reflection_entry = REFLECT_PROMPT_TEMPLATE.format(
        error=error_feedback, lesson=out.lesson, strategy=out.strategy
    )
    print(reflection_entry)

    # Sliding Window: giữ bộ nhớ không vượt quá ngưỡng
    state["reflection_memory"].append(reflection_entry)
    if len(state["reflection_memory"]) > SLIDING_WINDOW_SIZE:
        evicted = state["reflection_memory"].pop(0)
        print(f"[Sliding Window] Đã dọn bớt bài học cũ: '{evicted.splitlines()[0]}...'")

    state["trajectory"].append(f"Attempt {attempt} Reflection: {out.lesson}")
    return state


# ==============================================================================
# 3. ĐIỀU PHỐI VÒNG LẶP (Execution Loop)
# ==============================================================================
def run_reflexion():
    client = make_client()
    state: ReflexionState = {
        "task": TASK,
        "current_solution": "",
        "trajectory": [],
        "reflection_memory": [],
        "attempt_count": 0,
        "success": False,
    }

    print(f"MODEL: {MODEL}")
    print(f"BẮT ĐẦU TÁC VỤ: {state['task']}")

    while not state["success"] and state["attempt_count"] < MAX_ATTEMPTS:
        # Bước 1: Actor sinh code
        state = actor_node(client, state)
        print("Code sinh ra:")
        print(state["current_solution"])

        # Bước 2: Evaluator đánh giá
        is_passed, feedback = evaluator_node(state)
        if is_passed:
            print(f"\n>> EVALUATOR: SUCCESS (Score = 1) - {feedback}")
            state["success"] = True
            break

        print(f"\n>> EVALUATOR: FAILED (Score = 0) - {feedback}")
        # Bước 3: Reflector rút kinh nghiệm (bỏ qua nếu đã hết lượt thử)
        if state["attempt_count"] < MAX_ATTEMPTS:
            state = reflector_node(client, state, feedback)

    print("\n" + "=" * 50)
    print("KẾT QUẢ CUỐI CÙNG:")
    print(f"- Trạng thái: {'THÀNH CÔNG' if state['success'] else 'THẤT BẠI'}")
    print(f"- Tổng số lần thử: {state['attempt_count']}")
    print(f"- Số bài học được lưu trong bộ nhớ: {len(state['reflection_memory'])}")
    print("- Trajectory:")
    for step in state["trajectory"]:
        print(f"   {step}")
    print("=" * 50)


if __name__ == "__main__":
    run_reflexion()
