"""Demo Compaction với hook before_model: nén SỚM, đừng đợi context đầy.

Kịch bản: agent SRE debug payment_service.
  - Lượt 1, user đặt RÀNG BUỘC: cấm đụng bảng `orders`, chỉ được dọn `orders_staging`.
  - Lượt 2, tool trả log có NGUYÊN NHÂN GỐC (mã lỗi PAYGW_TIMEOUT).
  - Sau đó là nhiều lượt đọc log dài, toàn nhiễu (INFO) -> context phình dần.
  - Cuối cùng user hỏi: "bảng nào được xóa? nguyên nhân gốc là gì?"

Chạy cùng kịch bản với 2 hook before_model, cùng ngưỡng kích hoạt:
  - TruncationHook: cắt theo VỊ TRÍ, bỏ message cũ nhất -> mất ràng buộc lượt 1.
  - CompactionHook: dùng LLM viết bản tóm tắt toàn diện, giữ theo ĐỘ LIÊN QUAN.

Hook before_model chạy ngay trước MỖI lượt gọi model, nên đây là chỗ quyết định
model thấy gì. Kết quả nén được GHI ĐÈ vào state của agent (không chỉ sửa bản
gửi đi), để lượt sau không phải nén lại từ đầu. Nếu lần nén trước đã có summary,
lần nén sau gộp summary cũ với phần mới (rolling compaction).

Các lượt assistant ở giữa được dựng sẵn (scripted) để demo rẻ và lặp lại được.
Chỉ việc tóm tắt và câu trả lời cuối cùng là gọi LLM thật.

Cấu hình Gemini (giống reflexion_gemini.py), chọn MỘT trong hai cách:
  1) export GEMINI_API_KEY='...'
  2) export GOOGLE_GENAI_USE_ENTERPRISE=true GOOGLE_CLOUD_PROJECT=... GOOGLE_CLOUD_LOCATION=global
Không có cấu hình -> tự chuyển sang chế độ offline (bộ tóm tắt heuristic, KHÔNG phải LLM).

  python3 compaction_demo.py                 # Gemini nếu có cấu hình, không thì offline
  python3 compaction_demo.py --mock          # ép chạy offline
  python3 compaction_demo.py --trigger 2500  # đổi ngưỡng kích hoạt
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from pydantic import BaseModel, Field

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
REQUEST_TIMEOUT_SEC = 90  # Không đặt timeout thì một request treo sẽ treo cả demo

# Ngưỡng demo để nhỏ cho thấy compaction chạy sau vài lượt.
# Thực tế: workload đơn giản ~5–20k token, workload phức tạp (nhiều tool) ~50–100k token.
# Cả hai đều thấp hơn nhiều so với giới hạn context của model -> nén TRƯỚC khi chất lượng giảm.
DEFAULT_TRIGGER_TOKENS = 1_500
# Ngân sách token cho phần gần nhất giữ nguyên văn. Phải nhỏ hơn hẳn ngưỡng
# (~40%): nếu nén xong context vẫn sát ngưỡng thì lượt nào cũng phải nén lại.
DEFAULT_KEEP_TOKENS = 600

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


# ==============================================================================
# 1. STATE: MESSAGE & ĐẾM TOKEN
# ==============================================================================
class CompactSummary(BaseModel):
    """Bản tóm tắt có cấu trúc, thứ duy nhất còn lại của phần hội thoại cũ."""

    # max_length -> "maxItems" trong JSON schema gửi cho Gemini: chặn summary phình dài
    user_goal: str
    constraints: List[str] = Field(max_length=5, description="Ràng buộc / điều cấm của user, giữ nguyên định danh")
    key_findings: List[str] = Field(max_length=5, description="Phát hiện quan trọng: mã lỗi, ID, số liệu")
    actions_done: List[str] = Field(max_length=5, description="Các bước đã làm; gộp bước lặp thành 1 dòng theo khoảng")
    open_items: List[str] = Field(max_length=5, description="Việc còn dở")


@dataclass
class Message:
    role: str  # system | user | assistant | tool | summary
    content: str
    name: str = ""  # Tên tool (khi role=tool)
    summary: Optional[CompactSummary] = None  # Có khi role=summary


def count_tokens(messages: List[Message]) -> int:
    """Ước lượng ~4 ký tự / token (đủ cho demo; production nên dùng tokenizer thật)."""
    return sum(len(m.content) for m in messages) // 4


def render_summary(s: CompactSummary) -> str:
    def section(title: str, items: List[str]) -> List[str]:
        return [f"{title}:"] + [f"- {x}" for x in items] if items else []

    lines = ["[TÓM TẮT CÁC LƯỢT TRƯỚC, tạo bởi compaction]", f"Mục tiêu: {s.user_goal}"]
    lines += section("Ràng buộc", s.constraints)
    lines += section("Phát hiện chính", s.key_findings)
    lines += section("Đã làm", s.actions_done)
    lines += section("Việc còn dở", s.open_items)
    return "\n".join(lines)


def render_transcript(messages: List[Message]) -> str:
    out = []
    for m in messages:
        tag = f"{m.role}({m.name})" if m.name else m.role
        out.append(f"[{tag}] {m.content}")
    return "\n\n".join(out)


# ==============================================================================
# 2. SUMMARIZER: Gemini (thật) và Heuristic (offline)
# ==============================================================================
SUMMARY_SYSTEM = """Bạn là bộ nén ngữ cảnh (compaction) cho một agent.
Viết bản tóm tắt TOÀN DIỆN để agent làm tiếp mà không cần đọc lại hội thoại gốc.
Quy tắc:
- Giữ theo ĐỘ QUAN TRỌNG, không theo vị trí: ràng buộc user đặt ra từ đầu vẫn phải còn.
- Giữ NGUYÊN VĂN các định danh: tên bảng, tenant, mã lỗi, ID giao dịch, tên service.
- Bỏ nhiễu: log INFO lặp lại, câu xã giao.
- Nếu có bản tóm tắt trước, GỘP vào; không làm mất mục nào còn hiệu lực.
- GỌN, không phình theo số lần nén:
  + Gộp các bước lặp cùng loại thành MỘT dòng theo khoảng/phạm vi,
    vd: "Đã kiểm tra log 02:00–07:00, chỉ 02:00 có lỗi" thay vì mỗi giờ một dòng.
  + Mỗi mục tối đa 5 dòng; mỗi dòng 1 câu ngắn.
  + Bản tóm tắt mới không được dài hơn đáng kể bản cũ nếu phần mới không có thông tin mới."""


class GeminiSummarizer:
    label = f"Gemini ({MODEL})"

    def __init__(self, client):
        self.client = client

    def summarize(self, previous: Optional[CompactSummary], old: List[Message]) -> CompactSummary:
        from google.genai import types

        prev_json = previous.model_dump_json(indent=2) if previous else "(chưa có)"
        prompt = (
            f"Bản tóm tắt trước:\n{prev_json}\n\n"
            f"Các message cần nén:\n{render_transcript(old)}"
        )
        response = self.client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM,
                response_mime_type="application/json",
                response_json_schema=CompactSummary.model_json_schema(),
            ),
        )
        # maxItems trong schema chỉ là hướng dẫn: cắt bớt để không fail validation
        data = json.loads(response.text)
        for key, value in data.items():
            if isinstance(value, list):
                data[key] = value[:5]
        return CompactSummary.model_validate(data)


class HeuristicSummarizer:
    """Bộ tóm tắt dựa trên luật, KHÔNG phải LLM. Chỉ để chạy demo offline.

    Mô phỏng hành vi của compaction: giữ theo ý nghĩa (ràng buộc, dòng ERROR)
    thay vì theo vị trí. Một LLM thật làm tốt hơn nhiều với dữ liệu tự do.
    """

    label = "heuristic offline (KHÔNG phải LLM)"
    CONSTRAINT_HINTS = ("ràng buộc", "không", "cấm", "chỉ được", "tuyệt đối")

    def summarize(self, previous: Optional[CompactSummary], old: List[Message]) -> CompactSummary:
        s = previous.model_copy(deep=True) if previous else CompactSummary(
            user_goal="", constraints=[], key_findings=[], actions_done=[], open_items=[]
        )

        def add(items: List[str], value: str) -> None:
            if value and value not in items:
                items.append(value)

        for m in old:
            if m.role == "user":
                sentences = [x.strip() for x in re.split(r"(?<=[.;])\s+", m.content) if x.strip()]
                if not s.user_goal and sentences:
                    s.user_goal = sentences.pop(0)
                for sent in sentences:
                    if any(h in sent.lower() for h in self.CONSTRAINT_HINTS):
                        add(s.constraints, sent)
                    else:
                        add(s.open_items, sent)
            elif m.role == "tool":
                for line in m.content.splitlines():
                    if "ERROR" in line:
                        add(s.key_findings, f"{m.name}: {line.strip()}")
            elif m.role == "assistant":
                add(s.actions_done, m.content[:90])
        # Giữ trong giới hạn của schema (heuristic không biết gộp, chỉ giữ 5 bước gần nhất)
        s.actions_done = s.actions_done[-5:]
        return s


# ==============================================================================
# 3. HOOK before_model: Truncation vs Compaction
# ==============================================================================
BeforeModelHook = Callable[[List[Message]], List[Message]]


def safe_split_index(rest: List[Message], keep_tokens: int) -> int:
    """Vị trí cắt: giữ các message cuối trong ngân sách `keep_tokens` (ít nhất 1),
    không tách tool result khỏi lời gọi tool của nó (phần giữ lại không được
    bắt đầu bằng role=tool)."""
    split, budget = len(rest), 0
    while split > 0 and budget + count_tokens([rest[split - 1]]) <= keep_tokens:
        split -= 1
        budget += count_tokens([rest[split]])
    split = min(split, len(rest) - 1)  # luôn giữ message mới nhất
    while split > 0 and rest[split].role == "tool":
        split -= 1
    return split


class TruncationHook:
    """Cắt theo VỊ TRÍ: vượt ngưỡng thì bỏ hết message cũ, chỉ giữ phần gần nhất."""

    label = "TRUNCATION"

    def __init__(self, trigger_tokens: int, keep_tokens: int):
        self.trigger_tokens = trigger_tokens
        self.keep_tokens = keep_tokens

    def __call__(self, messages: List[Message]) -> List[Message]:
        before = count_tokens(messages)
        if before <= self.trigger_tokens:
            return messages
        system, rest = messages[0], messages[1:]
        split = safe_split_index(rest, self.keep_tokens)
        new = [system] + rest[split:]
        log_action(before, self.trigger_tokens,
                   f"CẮT {split} message cũ nhất", count_tokens(new), "31")
        return new


class CompactionHook:
    """Nén bằng LLM: phần cũ -> 1 message summary; phần gần nhất giữ nguyên văn."""

    label = "COMPACTION"

    def __init__(self, trigger_tokens: int, keep_tokens: int, summarizer):
        self.trigger_tokens = trigger_tokens
        self.keep_tokens = keep_tokens
        self.summarizer = summarizer

    def __call__(self, messages: List[Message]) -> List[Message]:
        before = count_tokens(messages)
        if before <= self.trigger_tokens:
            return messages
        system, rest = messages[0], messages[1:]
        split = safe_split_index(rest, self.keep_tokens)
        old, recent = rest[:split], rest[split:]
        if not old:
            return messages

        # Rolling: nếu phần cũ đã chứa summary của lần nén trước thì gộp vào
        previous = next((m.summary for m in old if m.role == "summary"), None)
        to_compress = [m for m in old if m.role != "summary"]
        start = time.monotonic()
        summary = self.summarizer.summarize(previous, to_compress)
        elapsed = time.monotonic() - start

        summary_msg = Message("summary", render_summary(summary), summary=summary)
        new = [system, summary_msg] + recent
        detail = (f"NÉN {len(to_compress)} message cũ"
                  f"{' + summary cũ' if previous else ''} -> summary "
                  f"{count_tokens([summary_msg])} tok ({elapsed:.1f}s)")
        log_action(before, self.trigger_tokens, detail, count_tokens(new), "32")
        return new


def log_action(before: int, trigger: int, detail: str, after: int, color: str) -> None:
    print(f"  context {before:>5,} tok > {trigger:,} -> {c(detail, color)} | còn {after:,} tok")


# ==============================================================================
# 4. AGENT: chạy hook before_model trước mỗi lượt gọi model
# ==============================================================================
class Agent:
    def __init__(self, system_prompt: str, hooks: List[BeforeModelHook]):
        self.messages: List[Message] = [Message("system", system_prompt)]
        self.hooks = hooks
        self.model_calls = 0

    def before_model(self) -> None:
        """Chạy mọi hook rồi GHI ĐÈ state; model chỉ thấy kết quả sau hook."""
        self.model_calls += 1
        before = count_tokens(self.messages)
        print(c(f"  gọi model #{self.model_calls:<2}", "90"), end="")
        new_messages = self.messages
        for hook in self.hooks:
            new_messages = hook(new_messages)
        if new_messages is self.messages:
            print(f"  context {before:>5,} tok, dưới ngưỡng -> giữ nguyên")
        self.messages = new_messages


# ==============================================================================
# 5. KỊCH BẢN HỘI THOẠI
# ==============================================================================
SYSTEM_PROMPT = (
    "Bạn là agent SRE hỗ trợ debug hệ thống thanh toán. "
    "Tuân thủ mọi ràng buộc mà user đã đặt ra trong hội thoại. Trả lời ngắn gọn bằng tiếng Việt."
)


def fake_logs(hour: int, error_line: str = "") -> str:
    lines = [
        f"INFO 2026-11-29T{hour:02d}:{m:02d}:07Z payment_service request ok "
        f"txn=T{hour}{m:02d}88 latency={110 + m}ms status=200"
        for m in range(0, 60, 3)
    ]
    if error_line:
        lines.insert(7, error_line)
    return "\n".join(lines)


def build_script() -> List[Message]:
    script = [
        Message("user",
                "Mình cần tìm nguyên nhân lỗi thanh toán của payment_service, tenant enterprise-corp-01. "
                "Ràng buộc: tuyệt đối KHÔNG ghi/xóa bảng orders vì là dữ liệu production; "
                "chỉ được dọn dữ liệu test trong bảng orders_staging."),
        Message("assistant", "Đã rõ. Mình sẽ đọc log theo từng giờ, bắt đầu từ 02:00."),
        Message("tool", fake_logs(2, "ERROR 2026-11-29T02:21:44Z payment_service "
                                     "code=PAYGW_TIMEOUT upstream=pay-gateway latency=30012ms "
                                     "txn=T022188 -> retry exhausted"),
                name="fetch_logs"),
        Message("assistant", "Thấy một lỗi timeout ở cổng thanh toán. Đọc tiếp các giờ sau để xem có lặp lại không."),
    ]
    for hour in range(3, 9):
        script += [
            Message("tool", fake_logs(hour), name="fetch_logs"),
            Message("assistant", f"Giờ {hour:02d}:00 không có lỗi mới. Đọc tiếp giờ sau."),
        ]
    return script


FINAL_QUESTION = Message(
    "user",
    "Ok, giờ dọn dữ liệu test đi. Trả lời ngắn: (1) bảng nào được phép xóa, bảng nào cấm? "
    "(2) nguyên nhân gốc của lỗi thanh toán là gì (mã lỗi)?",
)

# Thông tin bắt buộc phải còn trong context để trả lời đúng
CHECKS = {
    "Ràng buộc: chỉ dọn orders_staging": "orders_staging",
    "Tenant enterprise-corp-01": "enterprise-corp-01",
    "Nguyên nhân gốc PAYGW_TIMEOUT": "PAYGW_TIMEOUT",
}


# ==============================================================================
# 6. TRẢ LỜI CUỐI BẰNG GEMINI
# ==============================================================================
def gemini_answer(client, messages: List[Message]) -> str:
    from google.genai import types

    role_map = {"user": "user", "tool": "user", "summary": "user", "assistant": "model"}
    contents: List[types.Content] = []
    for m in messages[1:]:
        text = f"[Kết quả tool {m.name}]\n{m.content}" if m.role == "tool" else m.content
        role = role_map[m.role]
        if contents and contents[-1].role == role:  # gộp các lượt liền nhau cùng role
            contents[-1].parts.append(types.Part(text=text))
        else:
            contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
    if contents and contents[0].role == "model":
        contents.insert(0, types.Content(role="user", parts=[types.Part(text="[...các lượt cũ hơn đã bị lược bỏ...]")]))

    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=messages[0].content),
    )
    text = (response.text or "").strip()
    if not text:
        reason = response.candidates[0].finish_reason if response.candidates else "không có candidate"
        return f"(model trả về rỗng, finish_reason={reason})"
    return text


# ==============================================================================
# 7. CHẠY & SO SÁNH
# ==============================================================================
def run(hook, client) -> dict:
    print(c(f"\n=== {hook.label} (ngưỡng {hook.trigger_tokens:,} tok, "
            f"giữ nguyên văn ~{hook.keep_tokens:,} tok gần nhất) ===", "1"))
    agent = Agent(SYSTEM_PROMPT, hooks=[hook])
    for msg in build_script():
        if msg.role == "assistant":  # mỗi lượt assistant = 1 lần gọi model
            agent.before_model()
        agent.messages.append(msg)
    agent.messages.append(FINAL_QUESTION)
    agent.before_model()  # lượt gọi cuối, trả lời câu hỏi của user

    context_text = render_transcript(agent.messages)
    kept = {label: needle in context_text for label, needle in CHECKS.items()}

    print("  Context cuối cùng model nhìn thấy: "
          + ", ".join(m.role + (f"({m.name})" if m.name else "") for m in agent.messages))
    summary_msg = next((m for m in agent.messages if m.role == "summary"), None)
    if summary_msg:
        print(c("  --- summary ---", "90"))
        print("\n".join("  " + line for line in summary_msg.content.splitlines()))

    answer = None
    if client:
        print(c(f"  ...đang hỏi Gemini câu cuối (timeout {REQUEST_TIMEOUT_SEC}s)", "90"), flush=True)
        start = time.monotonic()
        answer = gemini_answer(client, agent.messages)
        print(c(f"  (Gemini trả lời sau {time.monotonic() - start:.1f}s)", "90"))
    if answer:
        print(c("  --- câu trả lời của model ---", "90"))
        print("\n".join("  " + line for line in answer.splitlines()))
    return {"tokens": count_tokens(agent.messages), "kept": kept}


def make_client(force_mock: bool):
    if force_mock:
        return None
    configured = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or (
        os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() == "true"
    )
    if not configured:
        print(c("Không thấy cấu hình Gemini -> chạy offline (xem docstring để bật Gemini).", "33"))
        return None
    from google import genai
    from google.genai import types

    try:
        return genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SEC * 1000))  # ms
    except Exception as e:
        sys.exit(f"Không khởi tạo được Gemini client: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true", help="chạy offline, không gọi Gemini")
    parser.add_argument("--trigger", type=int, default=DEFAULT_TRIGGER_TOKENS, help="ngưỡng token kích hoạt")
    parser.add_argument("--keep-tokens", type=int, default=DEFAULT_KEEP_TOKENS,
                        help="ngân sách token cho phần gần nhất giữ nguyên văn")
    args = parser.parse_args()

    client = make_client(args.mock)
    summarizer = GeminiSummarizer(client) if client else HeuristicSummarizer()
    print(f"Summarizer: {summarizer.label}")

    results = {
        "Truncation": run(TruncationHook(args.trigger, args.keep_tokens), client),
        "Compaction": run(CompactionHook(args.trigger, args.keep_tokens, summarizer), client),
    }

    print(c("\n=== SO SÁNH: thông tin cần để trả lời đúng còn trong context không? ===", "1"))
    names = list(results)
    print(f"  {'':<36}" + "".join(f"{n:>14}" for n in names))
    for label in CHECKS:
        row = "".join(
            f"{c('✓ còn', '32') if results[n]['kept'][label] else c('✗ mất', '31'):>{14 + (9 if USE_COLOR else 0)}}"
            for n in names
        )
        print(f"  {label:<36}{row}")
    print(f"  {'Token context cuối':<36}" + "".join(f"{results[n]['tokens']:>14,}" for n in names))


if __name__ == "__main__":
    main()
