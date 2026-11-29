import os
import re
import sys
import textwrap
from typing import List

from google import genai
from pydantic import BaseModel, Field

# ==============================================================================
# HIỂN THỊ (màu ANSI, tự tắt khi không chạy trong terminal hoặc đặt NO_COLOR)
# ==============================================================================
USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
GREEN, RED, YELLOW, GRAY, BOLD, CYAN = "32", "31", "33", "90", "1", "36"
WIDTH = 74


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def score_bar(score: float) -> str:
    filled = round(score * 10)
    color = GREEN if score >= 0.7 else YELLOW if score >= 0.4 else RED
    return c("█" * filled, color) + c("░" * (10 - filled), GRAY) + f" {score:.2f}"


def wrap(label: str, text: str) -> List[str]:
    """Xuống dòng cho text, thụt lề thẳng hàng sau nhãn."""
    lines = textwrap.wrap(text, width=WIDTH - 12) or [""]
    return [f"{label:<8}{lines[0]}"] + [f"{'':<8}{line}" for line in lines[1:]]


def print_step_card(idx: int, step: str, verdict: "StepVerification") -> None:
    color = GREEN if verdict.is_valid else RED
    status = "✓ ĐÚNG" if verdict.is_valid else "✗ SAI"
    print(c(f"┌─ Bước {idx} " + "─" * (WIDTH - 9 - len(str(idx))), color))
    body = (
        wrap("Agent:", step)
        + [f"{'Điểm:':<8}{score_bar(verdict.score)}   {c(status, color + ';' + BOLD)}"]
        + wrap("Lý do:", verdict.verification_cot)
    )
    for line in body:
        print(c("│ ", color) + line)
    print(c("└" + "─" * (WIDTH - 1), color))


# ==============================================================================
# 1. THINKING VERIFIER (ThinkPRM): Gemini chấm từng bước suy luận
# ==============================================================================
class StepVerification(BaseModel):
    step_index: int = Field(description="Số thứ tự của bước đang kiểm tra")
    verification_cot: str = Field(
        description="Chuỗi suy luận kiểm chứng (verification chain-of-thought): phân tích xem bước này đúng hay sai và vì sao"
    )
    is_valid: bool = Field(description="True nếu bước suy luận hợp lệ, False nếu có lỗi")
    score: float = Field(ge=0.0, le=1.0, description="Điểm tin cậy từ 0.0 đến 1.0")


class ThinkPRM:
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        # google-genai 3.x mặc định gọi API v1 (không hỗ trợ JSON mode) -> chỉ định v1beta
        self.client = genai.Client(http_options={"api_version": "v1beta"})
        self.model_name = model_name

    def verify_step(
        self, problem: str, previous_steps: List[str], current_step: str, step_idx: int
    ) -> StepVerification:
        """Chấm điểm một bước suy luận dựa trên đề bài và các bước trước đó."""
        history = "\n".join(
            [f"Bước {i+1}: {s}" for i, s in enumerate(previous_steps)]
        ) or "Chưa có bước trước đó."

        prompt = f"""
Bạn là một Process Reward Model (Thinking Verifier).
Nhiệm vụ của bạn là kiểm tra tính đúng đắn của BƯỚC HIỆN TẠI trong quá trình giải bài toán.
Hãy suy luận kiểm chứng cẩn thận trước khi kết luận đúng/sai.
Trong verification_cot, viết 2-3 câu ngắn gọn bằng tiếng Việt, có dấu cách sau mỗi dấu chấm.

[Đề bài]:
{problem}

[Các bước đã thực hiện]:
{history}

[Bước hiện tại (Bước {step_idx}) cần kiểm tra]:
{current_step}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": StepVerification,
                "temperature": 0.0,  # Giữ ổn định khi chấm điểm
            },
        )
        return StepVerification.model_validate_json(response.text)

    def evaluate_trajectory(
        self, problem: str, steps: List[str], early_stop: bool = True
    ) -> dict:
        """Chấm từng bước trong chuỗi suy luận (B1 -> B2 -> B3), in thẻ kết quả từng bước."""
        results: List[StepVerification] = []
        valid_history: List[str] = []

        for idx, step in enumerate(steps, start=1):
            print(c(f"⏳ Gemini đang kiểm tra Bước {idx}...", GRAY))
            verdict = self.verify_step(problem, valid_history, step, idx)
            results.append(verdict)
            print_step_card(idx, step, verdict)

            if not verdict.is_valid and early_stop:
                skipped = len(steps) - idx
                if skipped:
                    print(c(f"⛔ Dừng sớm tại Bước {idx}: bỏ qua {skipped} bước sau "
                            f"vì chúng dựa trên kết quả sai.", RED + ";" + BOLD))
                break

            valid_history.append(step)
            print(c("   │\n   ▼", GRAY))

        # Điểm tổng của chuỗi thường là tích (product) hoặc giá trị nhỏ nhất (min) của các bước
        min_score = min(r.score for r in results) if results else 0.0
        return {
            "passed": all(r.is_valid for r in results) and len(results) == len(steps),
            "min_step_score": min_score,
            "details": results,
        }


# ==============================================================================
# 2. TỔNG KẾT: sơ đồ chuỗi bước + so sánh ORM và PRM
# ==============================================================================
def print_summary(steps: List[str], report: dict, expected_answer: str) -> None:
    details = report["details"]

    # Sơ đồ: [B1 ✓ 1.00] ──▶ [B2 ✗ 0.10] ──▶ [B3 · bỏ qua]
    nodes = []
    for i in range(len(steps)):
        if i < len(details):
            v = details[i]
            color = GREEN if v.is_valid else RED
            nodes.append(c(f"[B{i+1} {'✓' if v.is_valid else '✗'} {v.score:.2f}]", color + ";" + BOLD))
        else:
            nodes.append(c(f"[B{i+1} · bỏ qua]", GRAY))

    # ORM chỉ nhìn đáp án cuối cùng của agent
    found = re.findall(r"\d[\d.]*đ", steps[-1])
    agent_answer = found[-1] if found else steps[-1]
    orm_ok = agent_answer == expected_answer
    first_error = next((i + 1 for i, v in enumerate(details) if not v.is_valid), None)

    print("\n" + c("═" * WIDTH, CYAN))
    print(c(" TỔNG KẾT", CYAN + ";" + BOLD))
    print(c("═" * WIDTH, CYAN))
    print(" Chuỗi suy luận:  " + c(" ──▶ ", GRAY).join(nodes))
    print(f" Điểm chuỗi (min): {score_bar(report['min_step_score'])}")
    print(f" Số lần gọi LLM:   {len(details)}/{len(steps)}")
    print()
    print(c(" ORM - chỉ chấm đáp án cuối:", BOLD))
    mark = c("✓ Đúng", GREEN) if orm_ok else c("✗ Sai", RED)
    print(f"   Agent trả lời {agent_answer}, đáp án đúng {expected_answer}  →  {mark}"
          + ("" if orm_ok else c("  (nhưng không biết sai ở bước nào)", GRAY)))
    print(c(" PRM - chấm từng bước:", BOLD))
    if first_error:
        print(f"   {c(f'✗ Lỗi nằm ở Bước {first_error}', RED)}: {steps[first_error - 1]}")
    else:
        print(f"   {c('✓ Mọi bước đều hợp lệ', GREEN)}")
    print(c("═" * WIDTH, CYAN))


# ==============================================================================
# 3. CHẠY THỬ: chuỗi suy luận có lỗi ở Bước 2 (giống sơ đồ B1 -> B2 -> B3)
# ==============================================================================
if __name__ == "__main__":
    problem = (
        "Một cửa hàng bán áo giá 200.000đ, giảm giá 20%, sau đó tính thêm thuế VAT 10% "
        "trên giá đã giảm. Hỏi khách phải trả bao nhiêu?"
    )
    expected_answer = "176.000đ"  # 200.000 → giảm 20% còn 160.000 → +10% VAT = 176.000

    # Giả lập chuỗi suy luận của Agent (Bước 2 cố tình tính sai)
    agent_steps = [
        "Tính số tiền được giảm: 200.000 * 20% = 40.000đ. Giá sau giảm là 200.000 - 40.000 = 160.000đ.",
        "Tính thuế VAT 10% trên giá gốc: 200.000 * 10% = 20.000đ.",  # <-- LỖI Ở ĐÂY (phải tính trên 160.000đ)
        "Tổng số tiền khách phải trả là: 160.000 + 20.000 = 180.000đ.",
    ]

    print(c("═" * WIDTH, CYAN))
    print(c(" PROCESS REWARD MODEL - chấm điểm TỪNG BƯỚC suy luận", CYAN + ";" + BOLD))
    print(c("═" * WIDTH, CYAN))
    for line in wrap("Đề bài:", problem):
        print(" " + line)
    print()

    prm = ThinkPRM()
    report = prm.evaluate_trajectory(problem, agent_steps, early_stop=True)
    print_summary(agent_steps, report, expected_answer)
