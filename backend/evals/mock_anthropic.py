"""
A mock of the Claude Messages API that streams real SSE events, for end-to-end testing without a key.

    uv run uvicorn evals.mock_anthropic:app --port 8787
    # then start the backend with ANTHROPIC_API_URL=http://127.0.0.1:8787/v1/messages ANTHROPIC_API_KEY=mock

It plays a fixed, sensible script: read the job post -> score -> track + draft -> final answer.
"""

import asyncio
import json
import os
import re

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

REQS = [
    {"text": "5+ years professional software engineering", "importance": "must"},
    {"text": "Strong Python with FastAPI or Django", "importance": "must"},
    {"text": "Building RAG systems with LLM APIs", "importance": "must"},
    {"text": "Kubernetes and Terraform", "importance": "must"},
    {"text": "CI/CD with GitHub Actions", "importance": "must"},
    {"text": "Rust", "importance": "nice"},
    {"text": "TypeScript and React", "importance": "nice"},
]


# Slower settings make screen recordings readable: MOCK_WORD_DELAY=0.04 MOCK_TTFT=0.6
WORD_DELAY = float(os.environ.get("MOCK_WORD_DELAY", "0.01"))
TTFT = float(os.environ.get("MOCK_TTFT", "0.15"))


def _plan(messages: list) -> tuple[list, str]:
    """Decide the next assistant turn from how far the conversation has got."""
    last_user = messages[-1]
    results = [b for b in last_user["content"] if isinstance(last_user["content"], list) and b.get("type") == "tool_result"]
    def user_text(m):   # the real API accepts a string or a list of blocks (we add a cache marker, so a list)
        if isinstance(m["content"], str):
            return m["content"]
        texts = [b.get("text", "") for b in m["content"] if b.get("type") == "text"]
        return "\n".join(texts) if texts and not any(b.get("type") == "tool_result" for b in m["content"]) else None
    text = next(t for m in reversed(messages) if m["role"] == "user" and (t := user_text(m)) is not None)
    done_tools = [b["name"] for m in messages if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"]

    if not results and "tracker" in text.lower() and "score_resume" in done_tools:
        found = re.findall(r'score_after\\?"?: (\d+)|\\?"score\\?": (\d+)', json.dumps(messages))
        score = next((a or b for a, b in reversed(found)), None)
        return [{"type": "text", "text": "I'll add it to your tracker and draft a short note. Both need your OK."},
                {"type": "tool_use", "id": "toolu_track2", "name": "track_application",
                 "input": {"action": "add", "company": "Acme Robotics", "role": "Senior AI Engineer",
                           "match_score": int(score) if score else None,
                           "notes": "Remote, US. Tailored 88 → 92. Gap: Rust (nice to have)."}},
                {"type": "tool_use", "id": "toolu_draft2", "name": "save_outreach_draft",
                 "input": {"channel": "linkedin", "recipient": "Hiring manager",
                           "body": "Hi! I saw the Senior AI Engineer role. I built a RAG assistant on the Claude API "
                                   "and an LLM eval harness that runs in CI, and I've run Python services on "
                                   "Kubernetes with Terraform. Would you be open to a quick chat?"}}], "tool_use"
    if not results:
        if len(text) < 200:
            return [{"type": "text", "text": "Paste a job post (or its URL) and I'll score your resume against it."}], "end_turn"
        return [{"type": "text", "text": "I'll read the job post first."},
                {"type": "tool_use", "id": "toolu_read", "name": "read_job_post", "input": {"from_message": True}}], "tool_use"
    if "record_job_details" not in done_tools:
        job = json.loads(results[0]["content"]) if not results[0].get("is_error") else {}
        sig = job.get("signals", {})
        return [{"type": "tool_use", "id": "toolu_details", "name": "record_job_details", "input": {
            "job_id": job.get("job_id"), "title": "Senior AI Engineer", "company": "Acme Robotics",
            "seniority": sig.get("seniority", "unknown"), "work_mode": sig.get("work_mode") or "unknown",
            "visa": {"status": sig.get("visa", {}).get("status", "not_mentioned"),
                     **({"quote": sig["visa"]["quote"]} if sig.get("visa", {}).get("quote") else {})}}}], "tool_use"
    if "score_resume" not in done_tools:
        job = {"job_id": 1}
        return [{"type": "text", "text": "Now scoring your resume against the key requirements."},
                {"type": "tool_use", "id": "toolu_score", "name": "score_resume",
                 "input": {"job_id": job.get("job_id"), "requirements": REQS}}], "tool_use"
    if "tailor" in text.lower():
        if "get_resume_chunks" not in done_tools:
            return [{"type": "text", "text": "Reading your resume sections to tailor them."},
                    {"type": "tool_use", "id": "toolu_chunks", "name": "get_resume_chunks", "input": {}}], "tool_use"
        if "tailor_resume" not in done_tools:
            return [{"type": "text", "text": "Rewriting the bullets that support this job's requirements."},
                    {"type": "tool_use", "id": "toolu_tailor", "name": "tailor_resume", "input": {
                        "label": "Acme_AI_Engineer",
                        "edits": {
                            "summary-1": "Senior software engineer with 7 years of professional software engineering "
                                         "experience building Python (FastAPI) and TypeScript services, data pipelines "
                                         "and LLM-powered products, including RAG systems on LLM APIs. Comfortable "
                                         "owning features end to end, from design docs to on-call.",
                            "skills-5": "Frontend: React, Next.js, TypeScript",
                            "skills-1": "Languages: Python, TypeScript, JavaScript, SQL, Go (basic), Rust",
                        }}}], "tool_use"
        t = json.loads(results[0]["content"])
        return [{"type": "text", "text": f"## Tailored: {t['score_before']} → {t['score_after']}\n\n"
                 "**Rewrites:** Summary now leads with professional software engineering, FastAPI and RAG on LLM APIs; "
                 "Frontend skills line adds TypeScript (it's already in your languages).\n\n"
                 "**Rejected:** adding Rust to your languages, because it's not on your resume.\n\n"
                 "**Real gap:** Rust (nice to have).\n\n**Next step:** download the .docx from the card above, "
                 "give it a final read, and apply."}], "end_turn"
    if "track_application" not in done_tools:
        score = json.loads(results[0]["content"])["score"]
        return [{"type": "tool_use", "id": "toolu_track", "name": "track_application",
                 "input": {"action": "add", "company": "Acme Robotics", "role": "Senior AI Engineer", "match_score": score}},
                {"type": "tool_use", "id": "toolu_draft", "name": "save_outreach_draft",
                 "input": {"channel": "linkedin", "recipient": "Hiring manager",
                           "body": "Hi! I saw the Senior AI Engineer role. I built a RAG assistant on the Claude API "
                                   "and an LLM eval harness that runs in CI, and I've run Python services on "
                                   "Kubernetes with Terraform. Would you be open to a quick chat?"}}], "tool_use"
    score = re.search(r'"match_score": (\d+)', json.dumps(messages))
    s = score.group(1) if score else "?"
    return [{"type": "text", "text": f"## Match: {s}/100\n\n**Strong:** RAG on the Claude API, LLM evals in CI, "
             "Python/FastAPI, Kubernetes + Terraform, GitHub Actions.\n\n**Gaps:**\n- Rust (nice to have) isn't on "
             "your resume\n\nI saved it to your tracker as *saved* and drafted a LinkedIn note.\n\n**Next step:** "
             "review the draft on the Applications page and send it."}], "end_turn"


def _sse(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"


@app.post("/v1/messages")
async def messages(req: Request):
    body = await req.json()
    content, stop = _plan(body["messages"])
    in_tokens = len(json.dumps(body)) // 4

    async def stream():
        yield _sse("message_start", {"message": {"id": "msg_mock", "type": "message", "role": "assistant",
                                                 "model": body["model"], "content": [], "stop_reason": None,
                                                 "usage": {"input_tokens": in_tokens, "output_tokens": 1,
                                                           "cache_read_input_tokens": 0}}})
        await asyncio.sleep(TTFT)  # pretend time-to-first-token
        out = 0
        for i, block in enumerate(content):
            if block["type"] == "text":
                yield _sse("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}})
                for word in re.findall(r"\S+\s*", block["text"]):
                    out += 1
                    yield _sse("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": word}})
                    await asyncio.sleep(WORD_DELAY)
            else:
                yield _sse("content_block_start", {"index": i, "content_block": {**block, "input": {}}})
                raw = json.dumps(block["input"])
                for j in range(0, len(raw), 40):
                    yield _sse("content_block_delta", {"index": i, "delta": {"type": "input_json_delta", "partial_json": raw[j:j + 40]}})
                out += len(raw) // 4
            yield _sse("content_block_stop", {"index": i})
            yield "event: ping\ndata: {\"type\": \"ping\"}\n\n"
        yield _sse("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": out}})
        yield _sse("message_stop", {})

    return StreamingResponse(stream(), media_type="text/event-stream")
