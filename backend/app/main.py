"""FastAPI app: streaming chat (Server-Sent Events), tracker, drafts, resume upload, metrics."""

import hmac
import json
import logging
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from . import config, db, pricing, rag
from .agent import Agent, get_conversation
from .llm import AnthropicLLM

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Job Copilot API")
LLM_FACTORY = None  # tests set this to a function returning a fake model


def _token_ok(request: Request) -> bool:
    sent = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return hmac.compare_digest(sent.encode(), config.ACCESS_TOKEN.encode())


@app.middleware("http")
async def require_access_token(request: Request, call_next):
    """When COPILOT_ACCESS_TOKEN is set (any public deployment), every /api route but health needs it.
    Without this, anyone with the link could spend your API key and read your applications."""
    path = request.url.path
    if (config.ACCESS_TOKEN and path.startswith("/api/") and path != "/api/health"
            and request.method != "OPTIONS"):
        if not _token_ok(request):
            return JSONResponse({"detail": "Passcode required."}, status_code=401)
    return await call_next(request)


# CORS goes on last so it wraps everything, including the 401s above (the browser can read them).
app.add_middleware(CORSMiddleware, allow_origins=config.FRONTEND_ORIGINS, allow_methods=["*"], allow_headers=["*"])

_recent_chats: dict[str, deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")   # set by Render / Fly / most proxies
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def check_chat_limits(request: Request) -> None:
    now = time.time()
    if config.CHAT_RATE_LIMIT:
        q = _recent_chats[_client_ip(request)]
        while q and q[0] < now - 3600:
            q.popleft()
        if len(q) >= config.CHAT_RATE_LIMIT:
            raise HTTPException(429, f"Rate limit: {config.CHAT_RATE_LIMIT} messages per hour. Try again later.")
        q.append(now)
    if config.DAILY_BUDGET_USD and db.spend_since(now - 86400) >= config.DAILY_BUDGET_USD:
        raise HTTPException(429, f"Daily spending cap of ${config.DAILY_BUDGET_USD:.2f} reached. Try again tomorrow.")


class ChatRequest(BaseModel):
    message: str | None = None
    conversation_id: str | None = None
    approvals: dict[str, str] | None = None  # {tool_use_id: "approve" | "reject"}
    model: str | None = None                 # per-message choice, e.g. Haiku for quick scoring


class ApplicationIn(BaseModel):
    company: str | None = None
    role: str | None = None
    status: str | None = None
    url: str | None = None
    notes: str | None = None
    match_score: int | None = None


def allowed_models() -> list[str]:
    models = [m for m in pricing.PRICES if not config.ALLOWED_MODELS or m in config.ALLOWED_MODELS]
    return models or [config.MODEL]


@app.get("/api/health")
def health(request: Request):
    if config.ACCESS_TOKEN and not _token_ok(request):   # don't describe a private deployment to strangers
        return {"ok": True, "auth_required": True, "authorized": False}
    idx = rag.get_index()
    return {"ok": True, "auth_required": bool(config.ACCESS_TOKEN), "authorized": True, "model": config.MODEL,
            "models": allowed_models(), "demo": config.DEMO_MODE, "api_key_set": bool(config.ANTHROPIC_API_KEY),
            "resume": idx.source, "resume_chunks": len(idx.chunks), "retrieval": idx.mode}


@app.get("/api/sample-job")
def sample_job():
    """A ready-made job post, so a demo visitor can try the full flow in one click."""
    return {"text": (config.BACKEND_DIR / "data" / "jobs" / "acme_ai_engineer.txt").read_text(encoding="utf-8")}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    check_chat_limits(request)
    if req.model and req.model not in allowed_models():
        raise HTTPException(400, f"Unknown or unavailable model. Use one of: {', '.join(allowed_models())}")
    conv = get_conversation(req.conversation_id)
    agent = Agent(llm=LLM_FACTORY() if LLM_FACTORY else AnthropicLLM(model=req.model) if req.model else None)

    async def events():
        yield f"data: {json.dumps({'type': 'conversation', 'conversation_id': conv.id})}\n\n"
        async for ev in agent.run(conv, req.message, req.approvals):
            yield f"data: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/applications")
def applications():
    return db.list_applications()


@app.post("/api/applications")
def add_application(a: ApplicationIn):
    if not a.company or not a.role:
        raise HTTPException(400, "company and role are required")
    return db.add_application(a.company, a.role, a.status or "saved", a.url, None, a.match_score, a.notes)


@app.patch("/api/applications/{app_id}")
def update_application(app_id: int, a: ApplicationIn):
    if a.status and a.status not in db.APPLICATION_STATUSES:
        raise HTTPException(400, f"status must be one of {db.APPLICATION_STATUSES}")
    updated = db.update_application(app_id, **a.model_dump())
    if not updated:
        raise HTTPException(404, "not found")
    return updated


@app.get("/api/drafts")
def drafts():
    return db.list_drafts()


@app.post("/api/resume")
async def upload_resume(file: UploadFile = File(...)):
    if config.DEMO_MODE:
        raise HTTPException(403, "This live demo uses the sample resume. Run your own copy (see GitHub) to use yours.")
    suffix = Path(file.filename or "resume.txt").suffix.lower()
    if suffix not in (".pdf", ".docx", ".md", ".txt"):
        raise HTTPException(400, "Upload a .pdf, .docx, .md or .txt file")
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1_000_000:
        raise HTTPException(400, f"File too large ({config.MAX_UPLOAD_MB:g} MB max)")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
    text = rag.read_resume_file(Path(tmp.name))
    Path(tmp.name).unlink(missing_ok=True)
    if len(text.strip()) < 200:
        raise HTTPException(400, "Couldn't read enough text from that file (scanned PDFs aren't supported).")
    config.RESUME_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.RESUME_PATH.write_text(text, encoding="utf-8")
    # Keep the original file so tailored .docx files can reuse its formatting.
    for ext in (".docx", ".pdf", ".md", ".txt"):
        (config.DATA_DIR / f"resume_original{ext}").unlink(missing_ok=True)
    (config.DATA_DIR / f"resume_original{suffix}").write_bytes(data)
    idx = rag.set_resume_text(text, file.filename or "resume")
    return {"resume": idx.source, "chunks": len(idx.chunks), "retrieval": idx.mode}


@app.get("/api/resume-versions")
def resume_versions():
    return [{k: v for k, v in r.items() if k != "file_path"} for r in db.list_resume_versions()]


@app.get("/api/resume-versions/{version_id}/download")
def download_resume_version(version_id: int, fmt: str = "file"):
    v = db.get_resume_version(version_id)
    if not v:
        raise HTTPException(404, "not found")
    if fmt == "md":
        return PlainTextResponse(v["text"], headers={
            "Content-Disposition": f'attachment; filename="resume_v{version_id}.md"'})
    path = Path(v["file_path"] or "")
    if not path.exists():
        raise HTTPException(404, "file missing; tailor again to regenerate it")
    media = ("application/pdf" if path.suffix.lower() == ".pdf"
             else "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    return FileResponse(path, filename=path.name, media_type=media)


@app.get("/api/metrics")
def metrics(hours: int = 24 * 7):
    since = time.time() - hours * 3600
    calls = db.rows("SELECT * FROM llm_calls WHERE ts >= ? ORDER BY ts", (since,))
    tools = db.rows("SELECT * FROM tool_calls WHERE ts >= ? ORDER BY ts", (since,))
    guards = db.rows("SELECT * FROM guardrail_events WHERE ts >= ? ORDER BY ts DESC LIMIT 50", (since,))

    def pct(values, p):
        values = sorted(v for v in values if v is not None)
        if not values:
            return None
        i = min(len(values) - 1, max(0, round(p / 100 * (len(values) - 1))))
        return round(values[i], 1)

    convs = {}
    for c in calls:
        cv = convs.setdefault(c["conversation_id"], {"conversation_id": c["conversation_id"], "start": c["ts"],
                                                     "calls": 0, "cost_usd": 0.0, "latency_ms": 0.0, "tokens": 0})
        cv["calls"] += 1
        cv["cost_usd"] += c["cost_usd"] or 0
        cv["latency_ms"] += c["latency_ms"] or 0
        cv["tokens"] += (c["input_tokens"] or 0) + (c["output_tokens"] or 0) + (c["cache_read_tokens"] or 0)

    by_tool = {}
    for t in tools:
        bt = by_tool.setdefault(t["name"], {"name": t["name"], "calls": 0, "errors": 0, "blocked": 0, "lat": []})
        bt["calls"] += 1
        bt["errors"] += 0 if t["ok"] else 1
        bt["blocked"] += t["blocked"] or 0
        bt["lat"].append(t["latency_ms"])
    tool_rows = [{**{k: v for k, v in bt.items() if k != "lat"}, "p50_ms": pct(bt["lat"], 50), "p95_ms": pct(bt["lat"], 95)}
                 for bt in by_tool.values()]

    total_in = sum(c["input_tokens"] or 0 for c in calls)
    cache_read = sum(c["cache_read_tokens"] or 0 for c in calls)
    return {
        "window_hours": hours,
        "totals": {
            "llm_calls": len(calls),
            "conversations": len(convs),
            "cost_usd": round(sum(c["cost_usd"] or 0 for c in calls), 6),
            "input_tokens": total_in, "output_tokens": sum(c["output_tokens"] or 0 for c in calls),
            "cache_read_tokens": cache_read,
            "cache_hit_rate": round(cache_read / (cache_read + total_in), 3) if (cache_read + total_in) else None,
            "unknown_price_calls": sum(1 for c in calls if not c["known_price"]),
            "guardrail_events": len(guards),
        },
        "latency": {
            "llm_p50_ms": pct([c["latency_ms"] for c in calls], 50),
            "llm_p95_ms": pct([c["latency_ms"] for c in calls], 95),
            "ttft_p50_ms": pct([c["ttft_ms"] for c in calls], 50),
            "ttft_p95_ms": pct([c["ttft_ms"] for c in calls], 95),
        },
        "calls": [{k: c[k] for k in ("ts", "conversation_id", "step", "model", "input_tokens", "output_tokens",
                                     "cache_read_tokens", "cost_usd", "latency_ms", "ttft_ms", "stop_reason")}
                  for c in calls[-500:]],
        "conversations": sorted(convs.values(), key=lambda c: -c["start"])[:50],
        "tools": sorted(tool_rows, key=lambda t: -t["calls"]),
        "guardrails": guards,
    }
