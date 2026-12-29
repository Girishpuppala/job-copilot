"""SQLite storage: jobs, applications, outreach drafts, and per-call metrics for the dashboard."""

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import config

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    source TEXT NOT NULL,           -- 'pasted' or the URL
    text TEXT NOT NULL,
    injection_flags TEXT NOT NULL   -- JSON list of guardrail findings
);
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    company TEXT NOT NULL,
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    url TEXT,
    job_id INTEGER,
    match_score INTEGER,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    application_id INTEGER,
    channel TEXT NOT NULL,
    recipient TEXT,
    subject TEXT,
    body TEXT NOT NULL,
    flags TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS resume_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    job_id INTEGER,
    application_id INTEGER,
    base_source TEXT,
    text TEXT NOT NULL,
    score_before INTEGER,
    score_after INTEGER,
    edits TEXT NOT NULL,       -- JSON {chunk_id: new_text}, the accepted rewrites
    file_path TEXT
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    conversation_id TEXT,
    step INTEGER,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    cost_usd REAL,
    known_price INTEGER,
    latency_ms REAL,
    ttft_ms REAL,
    stop_reason TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    conversation_id TEXT,
    name TEXT NOT NULL,
    latency_ms REAL,
    ok INTEGER,
    blocked INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS guardrail_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    conversation_id TEXT,
    kind TEXT NOT NULL,
    detail TEXT
);
"""

APPLICATION_STATUSES = ["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"]


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # Columns added after the first release: add them to existing databases.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}
    if "details" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN details TEXT")
    if "scoring" not in cols:   # the requirements a job was scored against, so re-scoring is consistent
        conn.execute("ALTER TABLE jobs ADD COLUMN scoring TEXT")
    conn.commit()
    return conn


_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = _connect(config.DB_PATH)
    return _conn


def use_database(path: Path) -> None:
    """Point the app at another database file (tests and evals use a temporary one)."""
    global _conn
    if _conn is not None:
        _conn.close()
    _conn = _connect(path)


@contextmanager
def tx():
    with _lock:
        c = conn()
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise


def rows(sql: str, args=()) -> list[dict]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


# --- jobs ----------------------------------------------------------------------

def add_job(source: str, text: str, flags: list[str]) -> int:
    with tx() as c:
        cur = c.execute("INSERT INTO jobs (created, source, text, injection_flags) VALUES (?,?,?,?)",
                        (time.time(), source, text, json.dumps(flags)))
        return cur.lastrowid


def set_job_details(job_id: int, details: dict) -> None:
    with tx() as c:
        c.execute("UPDATE jobs SET details = ? WHERE id = ?", (json.dumps(details), job_id))


def set_job_scoring(job_id: int, scoring: dict) -> None:
    with tx() as c:
        c.execute("UPDATE jobs SET scoring = ? WHERE id = ?", (json.dumps(scoring), job_id))


_REQ_ID = re.compile(r"(?:requisition\s*id|job\s*id|req(?:uisition)?\s*(?:#|no\.?|number)|job\s*(?:#|no\.?|number))"
                     r"\s*[:#]?\s*([A-Za-z]{0,4}-?\d{3,})", re.I)


def _posting_id(text: str) -> str | None:
    m = _REQ_ID.search(text) or re.search(r"\b(JR\d{4,}|R-?\d{5,}|REQ-?\d{4,})\b", text)
    return m.group(1).upper().replace("-", "") if m else None


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def same_posting(a: str, b: str) -> bool:
    """Is b the same job post as a? Same requisition id, or most of the shorter text appears in the longer one
    (a trimmed copy and the full paste of one post count as the same)."""
    ida, idb = _posting_id(a), _posting_id(b)
    if ida and idb:
        return ida == idb
    wa, wb = _words(a), _words(b)
    small = min(len(wa), len(wb))
    return small >= 40 and len(wa & wb) / small >= 0.85


def find_same_posting(text: str) -> int | None:
    """Id of an already saved job that is this same posting (newest first)."""
    for other in rows("SELECT id, text FROM jobs ORDER BY id DESC"):
        if same_posting(text, other["text"]):
            return other["id"]
    return None


def update_job_text(job_id: int, text: str, flags: list[str]) -> None:
    with tx() as c:
        c.execute("UPDATE jobs SET text = ?, injection_flags = ? WHERE id = ?", (text, json.dumps(flags), job_id))


def previous_scoring(job_id: int) -> dict | None:
    """How this posting was scored before: {"job_id", "requirements", "score", "at"}. Looks at the job itself,
    then at other saved copies of the same posting (from before duplicates were merged)."""
    job = get_job(job_id)
    if not job:
        return None
    if job.get("scoring"):
        return {"job_id": job_id, **json.loads(job["scoring"])}
    for other in rows("SELECT id, text, scoring FROM jobs WHERE id != ? AND scoring IS NOT NULL ORDER BY id DESC",
                      (job_id,)):
        if same_posting(job["text"], other["text"]):
            return {"job_id": other["id"], **json.loads(other["scoring"])}
    return None


def get_job(job_id: int) -> dict | None:
    found = rows("SELECT * FROM jobs WHERE id = ?", (job_id,))
    return found[0] if found else None


# --- applications ----------------------------------------------------------------

def add_application(company, role, status="saved", url=None, job_id=None, match_score=None, notes=None) -> dict:
    now = time.time()
    with tx() as c:
        cur = c.execute(
            "INSERT INTO applications (created, updated, company, role, status, url, job_id, match_score, notes)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (now, now, company, role, status, url, job_id, match_score, notes))
        app_id = cur.lastrowid
    return get_application(app_id)


def update_application(app_id: int, **fields) -> dict | None:
    allowed = {k: v for k, v in fields.items()
               if k in {"company", "role", "status", "url", "match_score", "notes"} and v is not None}
    if allowed:
        sets = ", ".join(f"{k} = ?" for k in allowed)
        with tx() as c:
            c.execute(f"UPDATE applications SET {sets}, updated = ? WHERE id = ?",
                      (*allowed.values(), time.time(), app_id))
    return get_application(app_id)


def get_application(app_id: int) -> dict | None:
    found = rows("SELECT * FROM applications WHERE id = ?", (app_id,))
    return found[0] if found else None


def list_applications() -> list[dict]:
    out = rows("SELECT a.*, j.details AS job_details FROM applications a LEFT JOIN jobs j ON j.id = a.job_id"
               " ORDER BY a.updated DESC")
    for a in out:
        details = json.loads(a.pop("job_details") or "{}")
        a["seniority"] = details.get("seniority")
        a["visa"] = details.get("visa", {}).get("status")
        a["work_mode"] = details.get("work_mode")
    return out


# --- drafts -----------------------------------------------------------------------

def add_draft(application_id, channel, recipient, subject, body, flags) -> dict:
    with tx() as c:
        cur = c.execute(
            "INSERT INTO drafts (created, application_id, channel, recipient, subject, body, flags) VALUES (?,?,?,?,?,?,?)",
            (time.time(), application_id, channel, recipient, subject, body, json.dumps(flags)))
        draft_id = cur.lastrowid
    return rows("SELECT * FROM drafts WHERE id = ?", (draft_id,))[0]


def list_drafts() -> list[dict]:
    return rows("SELECT * FROM drafts ORDER BY created DESC")


# --- metrics ----------------------------------------------------------------------

def log_llm_call(**f) -> None:
    with tx() as c:
        c.execute(
            "INSERT INTO llm_calls (ts, conversation_id, step, model, input_tokens, output_tokens, cache_read_tokens,"
            " cache_write_tokens, cost_usd, known_price, latency_ms, ttft_ms, stop_reason, error)"
            " VALUES (:ts,:conversation_id,:step,:model,:input_tokens,:output_tokens,:cache_read_tokens,"
            " :cache_write_tokens,:cost_usd,:known_price,:latency_ms,:ttft_ms,:stop_reason,:error)",
            {"ts": time.time(), "error": None, **f})


def log_tool_call(conversation_id, name, latency_ms, ok, blocked=False) -> None:
    with tx() as c:
        c.execute("INSERT INTO tool_calls (ts, conversation_id, name, latency_ms, ok, blocked) VALUES (?,?,?,?,?,?)",
                  (time.time(), conversation_id, name, latency_ms, int(ok), int(blocked)))


def log_guardrail(conversation_id, kind, detail) -> None:
    with tx() as c:
        c.execute("INSERT INTO guardrail_events (ts, conversation_id, kind, detail) VALUES (?,?,?,?)",
                  (time.time(), conversation_id, kind, detail[:500]))


def spend_since(ts: float) -> float:
    return float(rows("SELECT COALESCE(SUM(cost_usd), 0) AS c FROM llm_calls WHERE ts >= ?", (ts,))[0]["c"])


def list_resume_versions() -> list[dict]:
    return rows("SELECT id, created, job_id, application_id, base_source, score_before, score_after, file_path"
                " FROM resume_versions ORDER BY created DESC")


def get_resume_version(version_id: int) -> dict | None:
    found = rows("SELECT * FROM resume_versions WHERE id = ?", (version_id,))
    return found[0] if found else None
