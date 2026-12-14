FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN uv pip install --system --no-cache-dir -r requirements.txt

COPY . .

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /app /app
RUN useradd -m app && chown -R app /app

USER app

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8080/health')"

CMD ["uv", "run", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "${PORT:-8080}"]