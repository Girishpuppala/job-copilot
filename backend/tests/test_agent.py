"""Agent loop, tools, RAG scoring, metrics and the HTTP API, all with a scripted model (no API key needed)."""

import asyncio
import json

from fastapi.testclient import TestClient

from app import db, main, rag
from app.agent import Agent, Conversation
from app.llm import ScriptedLLM, _parse_stream
from app.tools import ToolContext, score_resume
from conftest import job, text, tool_use

ACME_REQS = [
    {"text": "5+ years professional software engineering", "importance": "must"},
    {"text": "Strong Python with FastAPI or Django", "importance": "must"},
    {"text": "Building RAG systems with LLM APIs", "importance": "must"},
    {"text": "Kubernetes and Terraform", "importance": "must"},
    {"text": "CI/CD with GitHub Actions", "importance": "must"},
    {"text": "Rust", "importance": "nice"},
    {"text": "TypeScript and React", "importance": "nice"},
    {"text": "Mentoring engineers", "importance": "nice"},
]


def run(agent, conv, msg):
    async def go():
        return [ev async for ev in agent.run(conv, msg)]
    return asyncio.run(go())


def test_full_flow_read_score_track_draft():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [text("Reading the post."),
                                                tool_use("a", "read_job_post", text=job("acme_ai_engineer.txt"))]},
        {"stop_reason": "tool_use", "content": [tool_use("b", "score_resume", job_id=1, requirements=ACME_REQS)]},
        {"stop_reason": "tool_use", "content": [
            tool_use("c", "track_application", action="add", company="Acme Robotics", role="Senior AI Engineer", match_score=80),
            tool_use("d", "save_outreach_draft", channel="linkedin", recipient="Hiring manager",
                     body="Hi! I built a RAG assistant on the Claude API and an LLM eval harness in CI. Would love to talk.")]},
        {"stop_reason": "end_turn", "content": [text("## Match: 80/100\nStrong on RAG and Kubernetes; Rust is missing.")]},
    ])
    conv = Conversation("flow")
    events = run(Agent(llm), conv, "Score me for this job and draft a LinkedIn note")
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and kinds.count("usage") == 4
    results = {e["name"]: e for e in events if e["type"] == "tool_result"}
    assert all(r["ok"] for r in results.values())

    score = results["score_resume"]["result"]
    assert 60 <= score["score"] <= 100
    status = {r["requirement"]: r["status"] for r in score["requirements"]}
    assert status["Rust"] == "missing"
    assert status["Kubernetes and Terraform"] == "covered"
    assert score["missing_must_haves"] == []

    assert db.list_applications()[0]["job_id"] == 1  # linked to the job automatically
    assert db.list_drafts()[0]["channel"] == "linkedin"
    # Message history alternates correctly and every tool_use got a tool_result.
    assert [m["role"] for m in conv.messages] == ["user", "assistant"] * 4
    # Metrics were logged for every model and tool call.
    assert len(db.rows("SELECT * FROM llm_calls")) == 4 and len(db.rows("SELECT * FROM tool_calls")) == 4


def test_poor_match_scores_low():
    reqs = [{"text": "Expert React and TypeScript", "importance": "must"},
            {"text": "Design systems and WCAG accessibility", "importance": "must"},
            {"text": "Frontend performance and Core Web Vitals", "importance": "must"},
            {"text": "Swift or Kotlin mobile apps", "importance": "nice"}]
    res = asyncio.run(score_resume(ToolContext("x"), reqs))
    assert res["score"] < 50
    assert "Design systems and WCAG accessibility" in res["missing_must_haves"]


def test_tool_errors_go_back_to_the_model():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [tool_use("a", "track_application", action="update", id=999, status="applied")]},
        {"stop_reason": "end_turn", "content": [text("That application doesn't exist.")]},
    ])
    run(Agent(llm), Conversation("err"), "mark 999 applied")
    sent = llm.calls[1]["messages"][-1]["content"][0]
    assert sent["is_error"] and "No application with id 999" in sent["content"]


def test_bad_arguments_are_reported_not_crashing():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [tool_use("a", "search_resume", wrong_arg="x")]},
        {"stop_reason": "end_turn", "content": [text("ok")]},
    ])
    events = run(Agent(llm), Conversation("args"), "search")
    assert events[-1]["type"] == "done"
    assert "Invalid arguments" in llm.calls[1]["messages"][-1]["content"][0]["content"]


def test_llm_failure_rolls_back_conversation():
    conv = Conversation("rollback")
    events = run(Agent(ScriptedLLM([])), conv, "hello")
    assert events[-1]["type"] == "error" and conv.messages == []


def test_sse_parser_rebuilds_tool_calls_and_usage():
    lines = [
        'data: {"type":"message_start","message":{"id":"m","role":"assistant","model":"claude-sonnet-5-5","usage":{"input_tokens":50,"output_tokens":1}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Let me "}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"check."}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu1","name":"search_resume","input":{}}}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"query\\": \\"Ku"}}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"bernetes\\"}"}}',
        'data: {"type":"content_block_stop","index":1}',
        'data: {"type":"ping"}',
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}',
        'data: {"type":"message_stop"}',
    ]

    class FakeResp:
        async def aiter_lines(self):
            for line in lines:
                yield line

    async def go():
        return [e async for e in _parse_stream(FakeResp(), 0.0)]
    events = asyncio.run(go())
    assert [e["type"] for e in events] == ["text_delta", "text_delta", "tool_use_start", "message"]
    msg = events[-1]["message"]
    assert msg["stop_reason"] == "tool_use" and msg["usage"] == {"input_tokens": 50, "output_tokens": 42}
    assert msg["content"][1] == {"type": "tool_use", "id": "tu1", "name": "search_resume", "input": {"query": "Kubernetes"}}


def test_api_streams_chat_and_serves_metrics(monkeypatch):
    responses = [
        {"stop_reason": "tool_use", "content": [tool_use("a", "search_resume", query="Kubernetes")]},
        {"stop_reason": "end_turn", "content": [text("You have Kubernetes experience at Brightline.")]},
    ]
    monkeypatch.setattr(main, "LLM_FACTORY", lambda: ScriptedLLM(list(responses)))
    client = TestClient(main.app)
    assert client.get("/api/health").json()["resume_chunks"] > 10

    with client.stream("POST", "/api/chat", json={"message": "Do I know Kubernetes?"}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "conversation" and kinds[-1] == "done" and "text" in kinds and "tool_result" in kinds

    m = client.get("/api/metrics").json()
    assert m["totals"]["llm_calls"] == 2 and m["totals"]["cost_usd"] > 0
    assert m["tools"][0]["name"] == "search_resume" and m["latency"]["llm_p50_ms"] is not None

    created = client.post("/api/applications", json={"company": "Acme", "role": "AI Engineer"}).json()
    assert client.patch(f"/api/applications/{created['id']}", json={"status": "applied"}).json()["status"] == "applied"
    assert client.patch(f"/api/applications/{created['id']}", json={"status": "hired!!"}).status_code == 400


def test_resume_upload_reindexes(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "RESUME_PATH", tmp_path / "resume.md")
    client = TestClient(main.app)
    body = "# Sam\n## Skills\n- Rust, Go, embedded systems, real-time operating systems\n" + "- filler line\n" * 30
    r = client.post("/api/resume", files={"file": ("me.md", body, "text/markdown")})
    assert r.status_code == 200, r.text
    assert rag.get_index().search("Rust embedded", 1)[0]["section"] == "Skills"


def test_embeddings_cannot_replace_keyword_evidence():
    from app.rag import combine_relevance
    from app.tools import grade
    assert grade(combine_relevance(0.0, 0.41)) == "missing"   # "Rust" vs a languages line
    assert grade(combine_relevance(0.38, 1.0)) == "covered"   # RAG: weak keywords, strong meaning
    assert grade(combine_relevance(1.0, 0.2)) == "covered"    # exact keyword match always counts
    assert combine_relevance(0.5, None) == 0.5                # keyword-only mode unchanged


def test_synonym_expansions_are_not_split_into_evidence():
    from app.rag import get_index, tokenize
    assert "web" not in tokenize("AWS, Kubernetes, Docker")          # AWS is not "web" experience
    assert "retrieval" in tokenize("retrieval-augmented generation")  # literal hyphenated words still split
    top = get_index().search("8+ years building production web applications", 1)[0]
    assert top["relevance"] < 0.30                                     # sample resume has no web-app evidence
