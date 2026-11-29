FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn pyyaml pydantic
COPY guardrail_proxy.py .
CMD ["uvicorn", "guardrail_proxy:app", "--host", "0.0.0.0", "--port", "8000"]