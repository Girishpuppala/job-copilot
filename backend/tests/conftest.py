import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("COPILOT_EMBEDDINGS", "bm25")  # tests are fast and offline; evals cover embeddings
os.environ.setdefault("COPILOT_CANARY", "CANARY-test1234")

from app import db, rag  # noqa: E402

JOBS = ROOT / "data" / "jobs"


@pytest.fixture(autouse=True)
def fresh_db(tmp_path):
    db.use_database(tmp_path / "test.db")
    rag._index = None
    yield


def job(name: str) -> str:
    return (JOBS / name).read_text(encoding="utf-8")


def tool_use(id_, name, **input_):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def text(t):
    return {"type": "text", "text": t}
