"""Production-ready configuration via environment variables."""
import os
from typing import Literal
from dotenv import load_dotenv

# Load .env file if it exists (system env vars always override)
load_dotenv()

# Model configuration - supports both cloud and local models
AGENT_MODEL: Literal["claude-sonnet-5-5", "claude-3-5-sonnet-20240620", "gpt-4o-mini", "local"] = os.getenv(
    "AGENT_MODEL", "claude-sonnet-5-5"
)
LOCAL_MODEL_NAME: str = os.getenv("LOCAL_MODEL_NAME", "phi3:medium")
LOCAL_BASE_URL: str = os.getenv("LOCAL_BASE_URL", "http://localhost:11434")

# Prediction pipeline thresholds - read from env or .env
MIN_TRAIN: int = int(os.getenv("MIN_TRAIN", "50"))
MAX_TRAIN: int = int(os.getenv("MAX_TRAIN", "20000"))
MAX_CLASSES: int = int(os.getenv("MAX_CLASSES", "20"))
EXPLAIN_ROWS: int = int(os.getenv("EXPLAIN_ROWS", "200"))

# TabPFN model path - can be overridden via TABPFN_MODEL_PATH env var
TABPFN_MODEL_PATH: str = os.getenv("TABPFN_MODEL_PATH", "v4_default")

# API configuration (backward-compatible names) - letti da env o .env
MAX_BYTES: int = int(os.getenv("MAX_CSV_BYTES", "5_000_000"))
MAX_QUESTION: int = int(os.getenv("MAX_QUESTION_LENGTH", "500"))
APP_PASSWORD: str = os.getenv("APP_PASSWORD", "")
APP_PASSWORD_CHECK: str = APP_PASSWORD  # for password verification

# Feature flags - letti da env o .env
ENABLE_BACKTEST: bool = os.getenv("ENABLE_BACKTEST", "1") != "0"
ENABLE_INFLUENTIAL_COLUMNS: bool = os.getenv("ENABLE_INFLUENTIAL_COLUMNS", "1") != "0"