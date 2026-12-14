FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Ensure app user can run the app
RUN useradd -m app && chown -R app /app

ENV PATH="/usr/local/bin:$PATH"
ENV PORT=8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8080/health')"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]