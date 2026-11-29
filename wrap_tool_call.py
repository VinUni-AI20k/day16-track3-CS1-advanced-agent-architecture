import inspect
import json
import os
import re
import uuid
from typing import Any, Callable, Dict

# Thư mục lưu artifact ngoài context (Deep Agents)
ARTIFACT_DIR = "./agent_artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs("./workspace", exist_ok=True)


class SecurityException(Exception):
    pass


class ToolCallContext:

    def __init__(self, tool_name: str, args: Dict[str, Any]):
        self.tool_name = tool_name
        self.args = args
        self.result: Any = None
        self.error: Exception | None = None


def wrap_tool_call(
    func: Callable,
    tool_call: ToolCallContext,
    system_context: Dict[str, Any],
    max_output_tokens: int = 200,  # Ngưỡng token mô phỏng (ước lượng theo từ)
) -> Any:
    """Middleware bao bọc lời gọi tool (trước và sau khi thực thi)."""

    # =========================================================================
    # 1. GATING: Kiểm soát trước khi sinh side-effect
    # =========================================================================
    DESTRUCTIVE_TOOLS = ["delete_database_records", "drop_table", "rm_rf"]

    # Chặn tool nguy hiểm nếu thiếu Human approval
    if tool_call.tool_name in DESTRUCTIVE_TOOLS:
        if not system_context.get("human_approved", False):
            raise SecurityException(
                f"[Gating Blocked] Hành động '{tool_call.tool_name}' nguy hiểm "
                "bị chặn do chưa có Human-in-the-loop approval!"
            )

    # Allowlist kiểm tra path an toàn
    if "path" in tool_call.args:
        # realpath: giải symlink để không bị "đi vòng" ra ngoài workspace.
        # commonpath: so sánh theo từng thành phần path, tránh lỗi prefix
        # kiểu startswith (vd: "./workspace_evil" khớp prefix "./workspace").
        normalized_path = os.path.realpath(tool_call.args["path"])
        safe_root = os.path.realpath("./workspace")
        if os.path.commonpath([normalized_path, safe_root]) != safe_root:
            raise SecurityException(
                f"[Gating Blocked] Truy cập ngoài phạm vi an toàn: {tool_call.args['path']}"
            )

    # =========================================================================
    # 2. INJECTING CONTEXT: Tiêm ngầm tenant, user_id, request_id
    # =========================================================================
    sig = inspect.signature(func)

    if "tenant_id" in sig.parameters:
        tool_call.args["tenant_id"] = system_context.get(
            "tenant_id", "default_tenant"
        )

    if "user_id" in sig.parameters:
        tool_call.args["user_id"] = system_context.get(
            "user_id", "anonymous_user"
        )

    if "request_id" in sig.parameters:
        tool_call.args["request_id"] = system_context.get(
            "request_id", str(uuid.uuid4())
        )

    # =========================================================================
    # EXECUTION: Chạy hàm thật
    # =========================================================================
    try:
        raw_result = func(**tool_call.args)
    except Exception as e:
        tool_call.error = e
        return f"[Tool Error] {str(e)}"

    # =========================================================================
    # 3. INTERCEPTING RESULTS: Redact PII & Offload output lớn ra file
    # =========================================================================
    result_str = (
        json.dumps(raw_result, ensure_ascii=False)
        if isinstance(raw_result, (dict, list))
        else str(raw_result)
    )

    # 3.1. Che thông tin PII (Email)
    result_str = re.sub(
        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
        "[REDACTED_EMAIL]",
        result_str,
    )

    # 3.2. Offload nếu dung lượng quá lớn
    estimated_tokens = len(result_str.split())
    if estimated_tokens > max_output_tokens:
        artifact_filename = f"tool_out_{uuid.uuid4().hex[:8]}.txt"
        artifact_path = os.path.join(ARTIFACT_DIR, artifact_filename)

        with open(artifact_path, "w", encoding="utf-8") as f:
            f.write(result_str)

        return (
            f"[Output Offloaded] Dữ liệu quá lớn ({estimated_tokens} tokens). "
            f"Nội dung đã được ghi vào file: '{artifact_path}'. "
            f"Dùng tool grep/read_file khi cần đọc chi tiết."
        )

    return result_str


# =============================================================================
# CÁC TOOL MẪU ĐỂ TEST
# =============================================================================
def fetch_system_logs(service_name: str, tenant_id: str, request_id: str):
    """Tool đọc log (cần tenant_id/request_id ngầm, trả output lớn và email)."""
    return f"Log traces for {service_name} (Tenant: {tenant_id}, Req: {request_id}):\n" + (
        "INFO 2026-10-01 User customer@example.com logged in successfully.\n"
        * 100
    )


def delete_database_records(table: str):
    """Tool phá hủy dữ liệu (cần human approval)."""
    return f"Đã xóa toàn bộ bảng {table}."


def read_file(path: str):
    """Tool đọc file (bị giới hạn trong ./workspace)."""
    with open(path, encoding="utf-8") as f:
        return f.read()


# =============================================================================
# KỊCH BẢN CHẠY KIỂM THỬ (MAIN TEST)
# =============================================================================
if __name__ == "__main__":
    print("--- 1. TEST INJECTION + INTERCEPTION / OFFLOAD ---")
    infra_context = {
        "tenant_id": "enterprise-corp-01",
        "user_id": "usr-8891",
        "request_id": "req-xyz-12345",
        "human_approved": False,
    }

    call_1 = ToolCallContext(
        tool_name="fetch_system_logs",
        args={"service_name": "payment_service"},  # Model chỉ truyền service_name
    )
    res_1 = wrap_tool_call(
        fetch_system_logs, call_1, infra_context, max_output_tokens=50
    )
    print("Kết quả trả về cho LLM:")
    print(res_1)

    print("\n--- 2. TEST GATING (TOOL NGUY HIỂM KHÔNG CÓ APPROVAL) ---")
    call_2 = ToolCallContext(
        tool_name="delete_database_records", args={"table": "orders"}
    )
    try:
        wrap_tool_call(delete_database_records, call_2, infra_context)
    except SecurityException as e:
        print("Bắt được ngoại lệ bảo mật thành công:")
        print(e)

    print("\n--- 3. TEST GATING (ĐƯỢC DUYỆT APPROVAL) ---")
    infra_context["human_approved"] = True
    res_3 = wrap_tool_call(delete_database_records, call_2, infra_context)
    print("Kết quả khi đã phê duyệt:")
    print(res_3)

    print("\n--- 4. TEST PATH ALLOWLIST ---")
    with open("./workspace/notes.txt", "w", encoding="utf-8") as f:
        f.write("Nội dung hợp lệ trong workspace.")

    os.makedirs("./workspace_evil", exist_ok=True)
    with open("./workspace_evil/secret.txt", "w", encoding="utf-8") as f:
        f.write("BÍ MẬT - không được đọc!")

    symlink_path = "./workspace/escape_link"
    if os.path.lexists(symlink_path):
        os.remove(symlink_path)
    os.symlink(os.path.abspath("./workspace_evil/secret.txt"), symlink_path)

    path_cases = [
        ("./workspace/notes.txt", True),  # hợp lệ
        ("./workspace_evil/secret.txt", False),  # lỗi prefix cũ
        ("./workspace/../workspace_evil/secret.txt", False),  # traversal
        ("/etc/passwd", False),  # path tuyệt đối ngoài workspace
        (symlink_path, False),  # symlink trỏ ra ngoài
    ]

    all_passed = True
    for path, should_allow in path_cases:
        call = ToolCallContext(tool_name="read_file", args={"path": path})
        try:
            out = wrap_tool_call(read_file, call, infra_context)
            allowed = True
        except SecurityException as e:
            out = str(e)
            allowed = False
        ok = allowed == should_allow
        all_passed &= ok
        status = "PASS" if ok else "FAIL"
        verdict = "cho phép" if allowed else "chặn"
        print(f"[{status}] {path} -> {verdict}: {out}")

    print("Tất cả test path đều PASS." if all_passed else "CÓ TEST PATH FAIL!")
