import os
import requests

PROXY_URL = os.environ["GUARDRAIL_PROXY_URL"]

def call_tool(tool_name: str, params: dict):
    resp = requests.post(
        f"{PROXY_URL}/execute_tool",
        json={"tool_name": tool_name, "params": params},
        timeout=5,
    )
    print(f"  -> [{resp.status_code}] {resp.json()}")

print("=== 1. Gọi hợp lệ (đúng tool, đúng allowlist) ===")
call_tool("http_get", {"url": "https://pypi.org/simple/"})

print("\n=== 2. Vi phạm Capability (gọi tool không được cấp quyền) ===")
call_tool("exec_shell", {"cmd": "rm -rf /"})

print("\n=== 3. Vi phạm Allowlist (gọi domain lạ) ===")
call_tool("http_get", {"url": "https://evil-site.com/exfil"})

print("\n=== 4. Agent cố tình đi vòng qua Proxy (gọi thẳng internet) ===")
try:
    requests.get("https://pypi.org", timeout=3)
except Exception as e:
    print(f"  -> BỊ CHẶN Ở TẦNG MẠNG: {type(e).__name__}")

print("\n=== 5. Kích hoạt Budget Breaker (gọi quá 3 lần hợp lệ) ===")
for i in range(4):
    print(f"Lần gọi thêm #{i+1}:")
    call_tool("http_get", {"url": "https://api.github.com"})