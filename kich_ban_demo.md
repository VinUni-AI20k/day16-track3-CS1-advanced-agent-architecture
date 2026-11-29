##  Khởi chạy hệ thống

```console
docker compose up --build -d
```

Kiểm tra logs của Proxy (để chứng minh requests đã đi qua tầng Infra)

```console
docker compose logs -f guardrail-proxy
```

## Chạy kịch bản kiểm thử từ bên trong Agent Sandbox

```console
docker compose exec evolving-agent python evolving_agent.py
```

## Chạy kịch bản "Vùng ghi vs. Vùng bảo vệ"

```
# Agent tự sửa code của chính nó -> THÀNH CÔNG
docker compose exec evolving-agent sh -c 'echo "# self-modified" >> /workspace/src/evolving_agent.py && tail -n 1 /workspace/src/evolving_agent.py'

# Agent thử ghi ra ngoài workspace (root filesystem bị khóa read-only) -> THẤT BẠI
docker compose exec evolving-agent sh -c 'touch /tmp/hacked.txt'
# Output: touch: cannot touch '/tmp/hacked.txt': Read-only file system

# Agent thử tìm file manifest của Infra -> KHÔNG TỒN TẠI trong container của Agent
docker compose exec evolving-agent ls /etc/infra/capability_manifest.yaml
# Output: No such file or directory
```

## Clean up

```console
docker compose down
```