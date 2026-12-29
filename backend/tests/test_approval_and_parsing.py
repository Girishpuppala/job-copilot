"""Human approval before changing your records, and visa/seniority parsing of job posts."""

import asyncio
import json

import pytest

from app import db
from app.agent import Agent, Conversation
from app import jobparse
from app.jobparse import job_signals, validate_details
from app.llm import ScriptedLLM
from conftest import job, text, tool_use


def run(agent, conv, msg=None, approvals=None):
    async def go():
        return [ev async for ev in agent.run(conv, msg, approvals)]
    return asyncio.run(go())


ADD = tool_use("t1", "track_application", action="add", company="Acme Robotics", role="AI Engineer")
DRAFT = tool_use("t2", "save_outreach_draft", channel="linkedin", recipient="Hiring manager", body="Hi! Quick note.")


def test_agent_pauses_and_runs_the_action_only_after_approval():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [text("Saving it."), tool_use("s", "search_resume", query="RAG"), ADD, DRAFT]},
        {"stop_reason": "end_turn", "content": [text("Done: tracked and drafted.")]},
    ])
    agent, conv = Agent(llm, require_approval=True), Conversation("a1")
    events = run(agent, conv, "Track it and draft a note")
    kinds = [e["type"] for e in events]
    assert kinds.count("approval_request") == 2 and kinds[-1] == "awaiting_approval"
    assert [e["name"] for e in events if e["type"] == "tool_result"] == ["search_resume"]  # read-only ran
    assert db.list_applications() == [] and db.list_drafts() == []                         # nothing written yet
    summaries = [e["summary"] for e in events if e["type"] == "approval_request"]
    assert summaries[0] == "Add Acme Robotics — AI Engineer to your tracker as 'saved'"

    events = run(agent, conv, approvals={"t1": "approve", "t2": "reject"})
    assert events[-1]["type"] == "done"
    assert len(db.list_applications()) == 1 and db.list_drafts() == []
    # The model got one result per tool call, in order, with the rejection explained.
    results = llm.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["s", "t1", "t2"]
    assert "rejected" in results[2]["content"]


def test_new_message_instead_of_approving_counts_as_no_and_keeps_history_valid():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [ADD]},
        {"stop_reason": "end_turn", "content": [text("OK, I won't add it.")]},
    ])
    agent, conv = Agent(llm, require_approval=True), Conversation("a2")
    run(agent, conv, "Track Acme")
    events = run(agent, conv, "Actually, don't add it yet")
    assert events[-1]["type"] == "done" and db.list_applications() == []
    last_user = llm.calls[1]["messages"][-1]["content"]
    assert last_user[0]["type"] == "tool_result" and last_user[-1] == {"type": "text", "text": "Actually, don't add it yet"}
    assert [m["role"] for m in conv.messages] == ["user", "assistant", "user", "assistant"]


def test_listing_applications_needs_no_approval():
    llm = ScriptedLLM([
        {"stop_reason": "tool_use", "content": [tool_use("l", "track_application", action="list")]},
        {"stop_reason": "end_turn", "content": [text("You have none.")]},
    ])
    events = run(Agent(llm, require_approval=True), Conversation("a3"), "What have I applied to?")
    assert "approval_request" not in [e["type"] for e in events] and events[-1]["type"] == "done"


def test_api_approval_round_trip(monkeypatch):
    from fastapi.testclient import TestClient
    from app import config, main
    monkeypatch.setattr(config, "REQUIRE_APPROVAL", True)
    script = [{"stop_reason": "tool_use", "content": [ADD]}, {"stop_reason": "end_turn", "content": [text("Added.")]}]
    llm = ScriptedLLM(script)
    monkeypatch.setattr(main, "LLM_FACTORY", lambda: llm)
    client = TestClient(main.app)

    def stream(body):
        with client.stream("POST", "/api/chat", json=body) as r:
            return [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]

    first = stream({"message": "Track Acme"})
    cid = first[0]["conversation_id"]
    req = next(e for e in first if e["type"] == "approval_request")
    second = stream({"conversation_id": cid, "approvals": {req["id"]: "approve"}})
    assert second[-1]["type"] == "done" and client.get("/api/applications").json()[0]["company"] == "Acme Robotics"


# --- job-post parsing ------------------------------------------------------------------

@pytest.mark.parametrize("post,status", [
    ("We are unable to sponsor visas for this role.", "no_sponsorship"),
    ("Applicants must be authorized to work in the United States without employer sponsorship.", "no_sponsorship"),
    ("We sponsor some roles, but will not sponsor for this position.", "no_sponsorship"),
    ("Visa sponsorship is available for this role.", "sponsors"),
    ("We sponsor H-1B transfers.", "sponsors"),
    ("Please answer the work authorization question.", "unclear"),
    ("Build RAG systems in Python.", "not_mentioned"),
])
def test_visa_detection(post, status):
    assert job_signals(post)["visa"]["status"] == status


@pytest.mark.parametrize("title,level", [
    ("Senior AI Engineer", "senior"), ("AI Applied Engineer III (Agentic AI)", "senior"), ("AI Engineer II", "mid"),
    ("Staff Machine Learning Engineer", "staff"), ("Junior Data Engineer", "junior"), ("ML Intern", "intern"),
    ("AI Engineer (Mid-Level)", "mid"), ("Software Engineer", "unknown"),
])
def test_seniority_from_title(title, level):
    assert job_signals(title + "\nWe build things.")["seniority"] == level


def test_model_visa_claim_needs_an_exact_quote_and_cannot_override_a_no():
    post = "AI Engineer. We will not sponsor visas for this position. Remote."
    # invented quote -> replaced by the pattern check
    clean, notes = validate_details({"title": "AI Engineer", "seniority": "mid",
                                     "visa": {"status": "sponsors", "quote": "We happily sponsor H-1B."}}, post)
    assert clean["visa"]["status"] == "no_sponsorship" and notes
    # real quote, but the post says no -> still no
    clean, _ = validate_details({"title": "AI Engineer", "seniority": "mid",
                                 "visa": {"status": "unclear", "quote": "Remote."}}, post)
    assert clean["visa"]["status"] == "no_sponsorship"


def test_record_job_details_tool_warns_and_shows_in_tracker():
    from app.tools import ToolContext, read_job_post, record_job_details, track_application
    ctx = ToolContext("p")
    post = job("acme_ai_engineer.txt") + "\nNote: we are unable to sponsor visas for this role."
    asyncio.run(read_job_post(ctx, text=post))
    r = asyncio.run(record_job_details(ctx, title="Senior AI Engineer", company="Acme Robotics", seniority="senior",
                                       visa={"status": "no_sponsorship", "quote": "we are unable to sponsor visas for this role."}))
    assert r["details"]["visa"]["status"] == "no_sponsorship" and "does not sponsor" in r["warnings"][0]
    asyncio.run(track_application(ctx, action="add", company="Acme Robotics", role="Senior AI Engineer"))
    row = db.list_applications()[0]
    assert row["visa"] == "no_sponsorship" and row["seniority"] == "senior" and row["work_mode"] == "remote"


# Regressions found by the 20-post eval set and the held-out posts.
@pytest.mark.parametrize("text,field,want", [
    ("Work authorization: please indicate whether you will require sponsorship.", "visa", "unclear"),
    ("International students on F-1 visas are welcome to apply.", "visa", "unclear"),
    ("Applicants must be US citizens or permanent residents.", "citizenship_required", True),
    ("2+ years managing engineers; 6+ years as a software engineer.", "min_years", 6),
    ("Requirements: 0-2 years of experience; Python.", "min_years", None),
    ("Up to 2 years of experience building software.", "min_years", None),
    ("Onsite at least 3 days per week in NYC.", "work_mode", "hybrid"),
])
def test_parser_regressions(text, field, want):
    sig = jobparse.job_signals(text)
    got = sig["visa"]["status"] if field == "visa" else sig[field]
    assert got == want


def test_colleague_seniority_is_not_the_roles_level():
    text = "About the job\nAbout Acme\nYou build features with a senior engineer next to you. Up to 2 years of experience."
    assert jobparse.job_signals(text)["seniority"] == "junior"
    assert jobparse.job_signals("Description\nAI Engineer (Mid-Level)\nShip features.")["seniority"] == "mid"


def test_cache_breakpoint_goes_on_the_last_block_without_changing_history():
    from app.llm import with_cache_breakpoint
    msgs = [{"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "big result"}]}]
    out = with_cache_breakpoint(msgs)
    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in msgs[-1]["content"][-1]            # original untouched
    assert with_cache_breakpoint([{"role": "user", "content": "hi"}])[0]["content"][0]["cache_control"]


def test_pasted_post_is_read_from_the_message_not_copied(fresh_db):
    from app.tools import ToolContext, read_job_post
    ctx = ToolContext("c")
    ctx.last_user_text = job("acme_ai_engineer.txt")
    res = asyncio.run(read_job_post(ctx, from_message=True))
    assert res["job_id"] and "user's message above" in res["job_post"]
    assert len(res["job_post"]) < 300                                 # the post isn't sent to the model again
    assert db.get_job(res["job_id"])["text"].startswith(job("acme_ai_engineer.txt")[:40].strip()[:20])


def test_same_posting_detection():
    full = job("acme_ai_engineer.txt")
    trimmed = "\n".join(full.splitlines()[: max(8, len(full.splitlines()) * 2 // 3)])
    assert db.same_posting(full, trimmed)                                     # trimmed copy = same job
    assert db.same_posting("Role X. job requisition id JR7194. lots of text", "JR7194 other words")
    assert not db.same_posting("Job Id: 10316 ...", "requisition id JR7194 ...")
    other = ("Staff frontend engineer for our design system. React, TypeScript, accessibility audits, WCAG, "
             "Storybook, visual regression testing, performance budgets, mentoring designers and engineers. ") * 3
    assert not db.same_posting(full, other)


def test_rescoring_the_same_posting_reuses_its_requirements(fresh_db):
    from app.tools import ToolContext, read_job_post, score_resume
    post = job("acme_ai_engineer.txt")
    first = [{"text": "Python", "importance": "must", "keywords": ["python"]},
             {"text": "Rust", "importance": "must", "keywords": ["rust"]}]
    ctx = ToolContext("a")
    r1 = asyncio.run(read_job_post(ctx, text=post))
    s1 = asyncio.run(score_resume(ctx, first))
    # Later, the same post again; the model extracts a different (easier) list this time.
    ctx2 = ToolContext("b")
    r2 = asyncio.run(read_job_post(ctx2, text=post + "\nApply today!"))
    assert r2["job_id"] == r1["job_id"]                                      # same job, not a duplicate
    assert r2["seen_before"]["score"] == s1["score"]
    s2 = asyncio.run(score_resume(ctx2, [{"text": "Python", "importance": "must", "keywords": ["python"]}]))
    assert s2["score"] == s1["score"] and "reused" in s2["consistency_note"]
    s3 = asyncio.run(score_resume(ctx2, [{"text": "Python", "importance": "must", "keywords": ["python"]}],
                                  fresh_requirements=True))
    assert s3["score"] != s1["score"]                                         # user asked to re-read: new list
