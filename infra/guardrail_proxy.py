import yaml
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Infra Guardrail Proxy")

# Load manifest từ vùng read-only của infra
with open("/etc/infra/capability_manifest.yaml", "r") as f:
    MANIFEST = yaml.safe_load(f)

# Trạng thái ngân sách nằm hoàn toàn trên RAM/Redis của Infra (Agent không thể reset)
STATE = {"tool_calls": 0, "spent_usd": 0.0}

class ToolRequest(BaseModel):
    tool_name: str
    params: dict
    estimated_cost_usd: float = 0.01

@app.post("/execute_tool")
def execute_tool(req: ToolRequest):
    # 1. Kiểm tra Budget Breaker (Ngắt mạch)
    if STATE["tool_calls"] >= MANIFEST["budget"]["max_tool_calls_per_run"]:
        raise HTTPException(status_code=429, detail="BUDGET_BREAKER: Exceeded max tool calls")
    if STATE["spent_usd"] + req.estimated_cost_usd > MANIFEST["budget"]["max_cost_usd"]:
        raise HTTPException(status_code=429, detail="BUDGET_BREAKER: Exceeded max USD budget")

    # 2. Kiểm tra Capability Manifest
    if req.tool_name not in MANIFEST["allowed_tools"]:
        raise HTTPException(status_code=403, detail=f"CAPABILITY_DENIED: Tool '{req.tool_name}' is not allowed")

    # 3. Kiểm tra Allowlist (ví dụ cho http_get)
    if req.tool_name == "http_get":
        domain = urlparse(req.params.get("url", "")).netloc
        if domain not in MANIFEST["allowlist"]["http_domains"]:
            raise HTTPException(status_code=403, detail=f"ALLOWLIST_DENIED: Domain '{domain}' blocked")

    # Cập nhật ngân sách trước khi thực thi
    STATE["tool_calls"] += 1
    STATE["spent_usd"] += req.estimated_cost_usd

    # Thực thi tool an toàn tại đây...
    return {
        "status": "success",
        "tool": req.tool_name,
        "remaining_calls": MANIFEST["budget"]["max_tool_calls_per_run"] - STATE["tool_calls"]
    }