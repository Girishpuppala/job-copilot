import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("COPILOT_EMBEDDINGS", "bm25")  # tests are fast and offline; evals cover embeddings
os.environ.setdefault("COPILOT_CANARY", "CANARY-test1234")
os.environ.setdefault("COPILOT_REQUIRE_APPROVAL", "0")  # approval tests turn it on explicitly

from app import db, rag  # noqa: E402

JOBS = ROOT / "data" / "jobs"


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    """Every test gets its own database and data folder, and always uses the sample resume,
    so your real resume, applications and tailored files are never read or written."""
    from app import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "RESUME_PATH", tmp_path / "resume.md")  # absent -> sample resume
    db.use_database(tmp_path / "test.db")
    rag._index = None
    yield
    rag._index = None


def job(name: str) -> str:
    return (JOBS / name).read_text(encoding="utf-8")


def tool_use(id_, name, **input_):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def text(t):
    return {"type": "text", "text": t}
