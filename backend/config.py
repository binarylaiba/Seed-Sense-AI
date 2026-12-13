"""Backend settings, read from environment variables (or a .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Storage
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", PROJECT_ROOT / "data" / "seedsense.db"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", PROJECT_ROOT / "data" / "uploads"))

# Upload limits
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_FILES_PER_UPLOAD = int(os.getenv("MAX_FILES_PER_UPLOAD", "100"))
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Inspection rules
CATEGORIES = ("ND", "LD", "MD", "HD")
CATEGORY_NAMES = {
    "ND": "No Damage",
    "LD": "Low Damage",
    "MD": "Medium Damage",
    "HD": "High Damage",
}
# Any prediction below this confidence is sent for human review,
# whatever the agent itself says.
REVIEW_CONFIDENCE_THRESHOLD = float(os.getenv("REVIEW_CONFIDENCE_THRESHOLD", "0.7"))

# Agent calls (Groq rate limits): retries per image, with backoff
AGENT_MAX_RETRIES = int(os.getenv("AGENT_MAX_RETRIES", "2"))
AGENT_RETRY_BACKOFF_SECONDS = float(os.getenv("AGENT_RETRY_BACKOFF_SECONDS", "2"))

# "auto": use the real agents package if it can be imported, else the mock.
# "mock": always use the mock.  "real": fail at startup if agents are missing.
AGENT_MODE = os.getenv("AGENT_MODE", "auto").lower()

# Seconds the mock agent waits per image, to mimic real LLM latency in demos/tests.
MOCK_DELAY_SECONDS = float(os.getenv("MOCK_DELAY_SECONDS", "0"))
