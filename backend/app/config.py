"""Settings, read once from environment variables (or backend/.env)."""

import os
import secrets
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("COPILOT_DATA_DIR", BACKEND_DIR / "data"))


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader so you don't have to set variables in every new terminal."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BACKEND_DIR / ".env")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_API_URL = os.environ.get("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages")
MODEL = os.environ.get("COPILOT_MODEL", "claude-haiku-5-5" if os.environ.get("COPILOT_DEMO_MODE", "0")
                       in ("1", "true", "yes") else "claude-sonnet-5-5")
MAX_TOKENS = int(os.environ.get("COPILOT_MAX_TOKENS", "4096"))
MAX_STEPS = int(os.environ.get("COPILOT_MAX_STEPS", "10"))           # model calls per user turn
# Pause for the user's OK before changing the tracker or saving outreach drafts.
REQUIRE_APPROVAL = os.environ.get("COPILOT_REQUIRE_APPROVAL", "1") not in ("0", "false", "no")
MAX_TOOL_CALLS = int(os.environ.get("COPILOT_MAX_TOOL_CALLS", "20"))  # tool calls per user turn

DB_PATH = Path(os.environ.get("COPILOT_DB", DATA_DIR / "copilot.db"))
RESUME_PATH = Path(os.environ.get("COPILOT_RESUME", DATA_DIR / "resume.md"))
# The sample ships with the code, so it's found even when DATA_DIR points at a server's empty disk.
SAMPLE_RESUME_PATH = DATA_DIR / "sample_resume.md"
if not SAMPLE_RESUME_PATH.exists():
    SAMPLE_RESUME_PATH = BACKEND_DIR / "data" / "sample_resume.md"

# "auto" = local embeddings if fastembed + model are available, else keyword search (BM25).
EMBEDDINGS = os.environ.get("COPILOT_EMBEDDINGS", "auto")  # auto | fastembed | bm25
EMBED_MODEL = os.environ.get("COPILOT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Deployment safety. All off by default for local use; set them on the server.
ACCESS_TOKEN = os.environ.get("COPILOT_ACCESS_TOKEN", "")                         # passcode for every /api route but health
CHAT_RATE_LIMIT = int(os.environ.get("COPILOT_CHAT_RATE_LIMIT", "0"))             # chat messages per IP per hour (0 = off)
DAILY_BUDGET_USD = float(os.environ.get("COPILOT_DAILY_BUDGET_USD", "0"))         # stop chatting after this much spend in 24 h
MAX_UPLOAD_MB = float(os.environ.get("COPILOT_MAX_UPLOAD_MB", "5"))
# Public demo (e.g. a link on your resume): sample resume only, no uploads, a restricted model list.
DEMO_MODE = os.environ.get("COPILOT_DEMO_MODE", "0") in ("1", "true", "yes")
_allowed = os.environ.get("COPILOT_ALLOWED_MODELS", "claude-haiku-5-5" if DEMO_MODE else "")
ALLOWED_MODELS = [m.strip() for m in _allowed.split(",") if m.strip()]   # empty = every priced model

FRONTEND_ORIGINS = os.environ.get("COPILOT_FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")

# A random marker placed in the system prompt. If it ever shows up in a reply or a tool
# argument, the model was tricked into leaking its instructions, and the guardrail blocks it.
CANARY = os.environ.get("COPILOT_CANARY", "CANARY-" + secrets.token_hex(6))
