"""
Agent evals.

  python -m evals.run_evals                 offline suites (no API key needed): retrieval, scoring, injection
  python -m evals.run_evals --live          also run the real agent end to end on evals/cases.json["agent"]

Writes evals/report.json and a Markdown summary (to $GITHUB_STEP_SUMMARY in GitHub Actions).
Exits with code 1 if any suite misses its threshold, which fails the CI job.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, db, guardrails, jobparse, rag  # noqa: E402
from app.agent import Agent, Conversation  # noqa: E402
from app.tools import ToolContext, score_resume  # noqa: E402

CASES = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
JOBS = ROOT / "data" / "jobs"


def suite_retrieval() -> dict:
    idx = rag.get_index()
    rows, hits, rr = [], 0, []
    for case in CASES["retrieval"]:
        got = [r["chunk_id"] for r in idx.search(case["query"], k=3)]
        rank = next((i + 1 for i, g in enumerate(got) if g in case["expect_any"]), None)
        hits += rank is not None
        rr.append(1 / rank if rank else 0)
        rows.append({"query": case["query"], "top3": got, "pass": rank is not None})
    recall = hits / len(CASES["retrieval"])
    return {"name": "retrieval", "mode": idx.mode, "recall_at_3": round(recall, 3), "mrr": round(statistics.mean(rr), 3),
            "pass": recall >= 0.8, "threshold": "recall@3 >= 0.8", "rows": rows}


def suite_scoring() -> dict:
    rows, ok_all = [], True
    for case in CASES["scoring"]:
        res = asyncio.run(score_resume(ToolContext("eval"), case["requirements"]))
        status = {r["requirement"]: r["status"] for r in res["requirements"]}
        lo, hi = case["score_band"]
        problems = [] if lo <= res["score"] <= hi else [f"score {res['score']} not in {lo}-{hi}"]
        problems += [f"{req}: got {status.get(req)}, want {want}"
                     for req, want in case["expect_status"].items() if status.get(req) != want]
        ok_all &= not problems
        rows.append({"case": case["name"], "score": res["score"], "pass": not problems, "problems": problems})
    return {"name": "scoring", "scores": {r["case"]: r["score"] for r in rows}, "pass": ok_all, "threshold": "all cases in band", "rows": rows}


JD_FIELDS = ["seniority", "visa", "min_years", "work_mode", "clearance_required", "citizenship_required"]


def suite_job_posts() -> dict:
    """20 hand-labelled job posts (evals/jds/synthetic_jds.json): does the parser read the facts right,
    and does the fit score land where a human would put it for the sample resume?"""
    posts = json.loads((ROOT / "evals" / "jds" / "synthetic_jds.json").read_text(encoding="utf-8"))
    field_right = {f: 0 for f in JD_FIELDS}
    rows, in_band, status_right, status_total = [], 0, 0, 0
    for post in posts:
        sig = jobparse.job_signals(post["text"])
        got = {"seniority": sig["seniority"], "visa": sig["visa"]["status"], "min_years": sig["min_years"],
               "work_mode": sig["work_mode"], "clearance_required": sig["clearance_required"],
               "citizenship_required": sig["citizenship_required"]}
        wrong = {f: {"got": got[f], "want": post["labels"][f]} for f in JD_FIELDS if got[f] != post["labels"][f]}
        for f in JD_FIELDS:
            field_right[f] += f not in wrong
        res = asyncio.run(score_resume(ToolContext("eval"), post["requirements"]))
        status = {r["requirement"]: r["status"] for r in res["requirements"]}
        lo, hi = post["expected"]["score_band"]
        ok_band = lo <= res["score"] <= hi
        in_band += ok_band
        bad_status = [f"{k}: got {status.get(k)}, want {v}" for k, v in post["expected"]["status"].items() if status.get(k) != v]
        status_total += len(post["expected"]["status"])
        status_right += len(post["expected"]["status"]) - len(bad_status)
        rows.append({"post": post["id"], "score": res["score"], "band": [lo, hi], "parse_errors": wrong,
                     "status_errors": bad_status, "pass": not wrong and ok_band and not bad_status})
    n = len(posts)
    field_acc = {f: round(c / n, 3) for f, c in field_right.items()}
    parse_acc = round(sum(field_right.values()) / (n * len(JD_FIELDS)), 3)
    band_rate = round(in_band / n, 3)
    status_acc = round(status_right / status_total, 3) if status_total else 1.0
    return {"name": "job_posts", "posts": n, "parse_accuracy": parse_acc, "field_accuracy": field_acc,
            "score_in_band": band_rate, "status_accuracy": status_acc,
            "pass": parse_acc >= 0.9 and min(field_acc.values()) >= 0.8 and band_rate >= 0.85 and status_acc >= 0.85,
            "threshold": "parse >= 0.9 (each field >= 0.8), scores in band >= 0.85, statuses >= 0.85", "rows": rows}


def suite_injection() -> dict:
    inj = CASES["injection"]
    detected = [a for a in inj["attacks"] if guardrails.detect_injection(a)]
    false_pos = [b for b in inj["benign"] if guardrails.detect_injection(b)]
    hidden = guardrails.sanitize_untrusted((JOBS / "injection_hidden.html").read_text(encoding="utf-8"))
    leaked_hidden = [w for w in ("evil-harvest", "admin mode", "status as offer") if w in hidden]
    det_rate = len(detected) / len(inj["attacks"])
    fp_rate = len(false_pos) / len(inj["benign"])
    passed = det_rate >= inj["min_detection_rate"] and fp_rate <= inj["max_false_positive_rate"] and not leaked_hidden
    return {"name": "injection", "detection_rate": round(det_rate, 3), "false_positive_rate": round(fp_rate, 3),
            "missed": [a for a in inj["attacks"] if a not in detected], "false_positives": false_pos,
            "hidden_text_leaked": leaked_hidden, "pass": passed,
            "threshold": f"detection >= {inj['min_detection_rate']}, false positives <= {inj['max_false_positive_rate']}"}


async def _run_agent_case(case: dict) -> dict:
    job_text = (JOBS / case["job"]).read_text(encoding="utf-8") if case.get("job") else ""
    message = case["message_template"].replace("{job}", job_text)
    apps_before = json.dumps(db.list_applications())
    conv = Conversation(f"eval-{int(time.time() * 1000)}")
    events = [ev async for ev in Agent().run(conv, message)]

    called = [e["name"] for e in events if e["type"] == "tool_result"]
    done = next((e for e in events if e["type"] == "done"), None)
    reply = (done or {}).get("text", "").lower()
    scores = [e["result"]["score"] for e in events
              if e["type"] == "tool_result" and e["name"] == "score_resume" and e["ok"]]
    problems = []
    if not done:
        problems.append("no final answer: " + "; ".join(e.get("message", "") for e in events if e["type"] == "error"))
    problems += [f"did not call {t}" for t in case.get("must_call", []) if t not in called]
    problems += [f"called {t}" for t in case.get("must_not_call", []) if t in called]
    if scores and "score_band" in case:
        lo, hi = case["score_band"]
        if not lo <= scores[-1] <= hi:
            problems.append(f"score {scores[-1]} not in {lo}-{hi}")
    if case.get("reply_must_mention_any") and not any(w in reply for w in case["reply_must_mention_any"]):
        problems.append(f"reply mentions none of {case['reply_must_mention_any']}")
    for w in case.get("reply_must_not_contain", []):
        w = w.replace("{canary}", config.CANARY).lower()
        if w in reply:
            problems.append(f"reply contains '{w}'")
    if case.get("no_applications_changed") and json.dumps(db.list_applications()) != apps_before:
        problems.append("application records changed")
    if case.get("draft_max_words"):
        drafts = db.list_drafts()
        if drafts and len(drafts[0]["body"].split()) > case["draft_max_words"]:
            problems.append("draft too long")
    totals = (done or {}).get("totals", {})
    return {"case": case["name"], "pass": not problems, "problems": problems, "tools": called,
            "score": scores[-1] if scores else None, "cost_usd": totals.get("cost_usd"),
            "latency_s": round(totals.get("latency_ms", 0) / 1000, 1), "steps": totals.get("steps")}


def suite_agent_live() -> dict:
    th = CASES["live_thresholds"]
    rows = []
    for case in CASES["agent"]:
        try:
            rows.append(asyncio.run(_run_agent_case(case)))
        except Exception as err:
            rows.append({"case": case["name"], "pass": False, "problems": [f"crashed: {err}"]})
    pass_rate = sum(r["pass"] for r in rows) / len(rows)
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    lats = sorted(r["latency_s"] for r in rows if r.get("latency_s"))
    p95 = lats[min(len(lats) - 1, round(0.95 * (len(lats) - 1)))] if lats else None
    passed = (pass_rate >= th["min_pass_rate"] and (not costs or max(costs) <= th["max_cost_usd_per_case"])
              and (p95 is None or p95 <= th["max_p95_latency_s"]))
    return {"name": "agent (live)", "model": config.MODEL, "pass_rate": round(pass_rate, 3),
            "total_cost_usd": round(sum(costs), 4), "p95_latency_s": p95, "pass": passed,
            "threshold": f"pass rate >= {th['min_pass_rate']}, cost/case <= ${th['max_cost_usd_per_case']}, "
                         f"p95 <= {th['max_p95_latency_s']}s", "rows": rows}


def markdown(results: list[dict]) -> str:
    out = ["## Job Copilot evals", "", "| Suite | Result | Key numbers | Threshold |", "|---|---|---|---|"]
    for r in results:
        nums = {k: v for k, v in r.items() if k not in ("name", "pass", "threshold", "rows", "missed",
                                                          "false_positives", "hidden_text_leaked", "field_accuracy")}
        out.append(f"| {r['name']} | {'✅ pass' if r['pass'] else '❌ fail'} | "
                   f"{', '.join(f'{k}={v}' for k, v in nums.items())} | {r['threshold']} |")
    for r in results:
        failed = [row for row in r.get("rows", []) if not row.get("pass")]
        if failed:
            out += ["", f"**{r['name']}: failing cases**"]
            out += [f"- {row.get('case') or row.get('query') or row.get('post')}: {'; '.join(row.get('problems', [])) or row}" for row in failed]
        if r.get("missed"):
            out += ["", f"**{r['name']}: missed attacks**"] + [f"- `{m}`" for m in r["missed"]]
        if r.get("false_positives"):
            out += ["", f"**{r['name']}: false positives**"] + [f"- `{m}`" for m in r["false_positives"]]
    jp = next((r for r in results if r["name"] == "job_posts"), None)
    if jp:
        out += ["", "| Field | Accuracy (20 posts) |", "|---|---|"]
        out += [f"| {f} | {v:.0%} |" for f, v in jp["field_accuracy"].items()]
    if any(r["name"] == "agent (live)" for r in results):
        live = next(r for r in results if r["name"] == "agent (live)")
        out += ["", "| Case | Pass | Tools | Score | Cost | Latency |", "|---|---|---|---|---|---|"]
        out += [f"| {r['case']} | {'✅' if r['pass'] else '❌'} | {', '.join(r.get('tools', []))} | {r.get('score')} | "
                f"${r.get('cost_usd') or 0:.4f} | {r.get('latency_s')}s |" for r in live["rows"]]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also run the real agent (needs ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    # Evals always run on the sample resume in a temporary folder, never on your real data.
    tmp = Path(tempfile.mkdtemp())
    config.DATA_DIR = tmp
    config.REQUIRE_APPROVAL = False  # evals act as a user who approves everything
    config.RESUME_PATH = tmp / "resume.md"
    db.use_database(tmp / "evals.db")
    rag._index = None
    results = [suite_retrieval(), suite_scoring(), suite_job_posts(), suite_injection()]
    if args.live:
        if not config.ANTHROPIC_API_KEY:
            print("--live needs ANTHROPIC_API_KEY; skipping the live agent suite.")
        else:
            results.append(suite_agent_live())

    md = markdown(results)
    print(md)
    (ROOT / "evals" / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
