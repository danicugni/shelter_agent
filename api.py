"""Web backend: serves the page and one endpoint, POST /api/ask."""
import io
import json
import logging
import os
import secrets
from pathlib import Path

import pandas as pd
from anthropic import Anthropic as _Anthropic
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent import answer, run
from prepare_data import URL, build
from config import AGENT_MODEL, LOCAL_BASE_URL, LOCAL_MODEL_NAME, MAX_BYTES, MAX_QUESTION, APP_PASSWORD_CHECK

# Make Anthropic available at module level for testing/backward-compatibility
Anthropic = _Anthropic

ROOT = Path(__file__).parent
MAX_BYTES, MAX_QUESTION = 5_000_000, 500
app = FastAPI(title="Shelter Agent")


def demo_table() -> pd.DataFrame:
    path = ROOT / "data" / "shelter.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        build(pd.read_csv(URL))[0].to_csv(path, index=False)
    return pd.read_csv(path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/ask")
def ask(
    question: str = Form(..., max_length=MAX_QUESTION),
    csv_file: UploadFile | None = File(None),
    x_app_password: str = Header(""),
):
    password = os.getenv("APP_PASSWORD", "")
    if password and not secrets.compare_digest(x_app_password.encode(), password.encode()):
        raise HTTPException(401, "Wrong password.")
    
    # Load data: use uploaded CSV if provided, otherwise default
    if csv_file is not None:
        raw = csv_file.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "The CSV is larger than 5 MB.")
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(400, "This file is not a readable CSV.")
    else:
        df = demo_table()
    
    try:
        if AGENT_MODEL == "local":
            from agent import LocalAnthropic
            client = LocalAnthropic(base_url=LOCAL_BASE_URL, model_name=LOCAL_MODEL_NAME)
        else:
            client = Anthropic()
        result = run(client, question, df)
    except Exception:
        logging.exception("Agent failed")
        raise HTTPException(502, "The agent could not answer. See the server log.")
    table = result["table"]
    if table is not None:
        result["table"] = json.loads(table.to_json(orient="records", double_precision=3))
    return result


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logging.warning(f"Validation error: {exc}")
    return {"error": "Invalid request data", "details": str(exc)}, 422