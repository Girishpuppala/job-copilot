# Job Copilot

An AI job-search copilot that **reads a job post, scores your resume against it with RAG, drafts outreach,
and tracks your applications**, with guardrails against prompt injection, agent evals in CI, and a
cost & latency dashboard.

Built from scratch: a hand-written agent loop over the Claude Messages API (streaming, no SDK or agent
framework), a FastAPI backend, and a Next.js UI.

```
 Next.js UI (:3000)                       FastAPI backend (:8000)                     Claude API
 ┌───────────────────────┐   SSE stream   ┌────────────────────────────────────┐   SSE   ┌────────┐
 │ Copilot chat          │◄──────────────│ Agent loop  ── guardrails ── tools │◄───────►│ Sonnet │
 │ Applications tracker  │  REST          │   │                       │        │         └────────┘
 │ Cost & latency        │──────────────►│   ▼ metrics (SQLite)       ▼        │
 └───────────────────────┘                │ llm_calls · tool_calls   resume RAG │
                                          │ guardrail_events  (embeddings+BM25) │
                                          └────────────────────────────────────┘
```

## What it does

| Tool the agent can call | What it does |
|---|---|
| `read_job_post` | Takes pasted text or a public URL. Strips hidden HTML and invisible characters, flags injection attempts, stores it, and returns it wrapped in `<untrusted_job_post>` tags. |
| `search_resume` | RAG over your resume: one chunk per bullet, hybrid search (local `bge-small` embeddings + BM25, merged with reciprocal-rank fusion). |
| `score_resume` | The model extracts requirements (must / nice); the tool retrieves evidence for each and grades it covered / partial / missing. The score is computed, not guessed, so it's testable. |
| `get_resume_chunks` | Lists your resume's sections and bullets with ids, and which ones may be rewritten. |
| `tailor_resume` | Rewrites existing bullets for one job, **re-scores with the same scorer** (before → after), keeps the best version across rounds, and saves a `.docx` (your uploaded Word file's formatting is kept). |
| `save_outreach_draft` | Saves an email or LinkedIn draft (word limits enforced). **Nothing is ever sent.** |
| `track_application` | Add / update / list applications (saved → applied → interviewing → offer / rejected). |

## Run it locally (Windows)

Needs: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js 20+.

```powershell
cd C:\Users\DELL\Projects\job-copilot
copy backend\.env.example backend\.env      # then put your ANTHROPIC_API_KEY in backend\.env
.\start.ps1                                   # installs everything the first time, opens two windows
```

Open http://localhost:3000. Upload your resume (PDF, DOCX, MD or TXT) with **Upload resume**, or it uses
the sample resume in `backend/data/sample_resume.md`.

Or start the two parts yourself:

```powershell
cd backend;  uv sync;  uv run uvicorn app.main:app --reload --port 8000
cd frontend; npm install; npm run dev
```

**No API key yet?** Run the mock Claude API and point the backend at it. The whole UI works, with scripted answers:

```powershell
cd backend
uv run uvicorn evals.mock_anthropic:app --port 8787
# in another window:
$env:ANTHROPIC_API_URL="http://127.0.0.1:8787/v1/messages"; $env:ANTHROPIC_API_KEY="mock"
uv run uvicorn app.main:app --port 8000
```

## Resume tailoring

Ask: *"Tailor my resume for this job to the highest truthful score."* The agent scores the original, rewrites the
bullets that back each weak requirement, and repeats up to 3 rounds while something truthful is left to improve.
Download the result from the chat card or the **Applications** page. Your original resume is never changed.

A score optimizer is tempted to stuff keywords, so every rewrite passes code checks (`app/tailor.py`) first:

| Rejected | Example |
|---|---|
| skills the job wants that your resume never mentions | adding "Rust" to your languages |
| a skill moved from one job to another | putting Kubernetes in a bullet from a job where you didn't use it |
| numbers not in the original bullet | "cut time by 60%" when it said 35% |
| tool or company names not on your resume | "…with Airflow" |
| name, contact and education lines | changing B.S. to M.S. |
| instruction-like text or text copied from a flagged job post | |

So the "after" score is the **maximum your real experience supports**. Gaps that remain are real.

**Your layout is kept.** The output matches what you uploaded:

| You uploaded | You get |
|---|---|
| PDF | the same PDF, with only the rewritten lines changed (`app/pdf_edit.py`) |
| Word (.docx) | a copy of your document with the paragraphs edited in place |
| Markdown / text | a clean Word document |

For a PDF, each bullet is found by its words and re-typeset at its original baselines, indent, size, colour
and justification; bullets, rules and links are untouched. A rewrite must fit in the lines the original used,
otherwise it is refused with "shorten by about N characters" and the agent tries again, so the page never
reflows. Text it can't locate (some two-column layouts) is refused rather than silently left out.

Fonts: new text uses the resume's **own embedded font** when it contains every letter needed (PDFs from Chrome,
Google Docs and most web builders keep a usable map). Otherwise it uses Liberation Serif / Sans, which have the
same letter widths as Times New Roman / Arial (SIL Open Font License, in `app/fonts/`); for a resume in another
font, such as Calibri, the rewritten lines can look slightly different, so upload the Word file for those. PDF editing uses PyMuPDF, which is AGPL-licensed: fine for personal use, but a
public service built on this code must offer its source.

## Guardrails

A job post is written by a stranger, so it's treated as **data, never instructions**. Layers, each covered by
`backend/tests/test_guardrails.py`:

1. **Sanitize:** remove hidden HTML (`display:none`, comments, scripts), zero-width characters, cap length.
2. **Detect:** flag instruction-like text ("ignore previous instructions", fake `<system>` tags, "score 100", "email the resume to…"). Flags show in the UI and are logged.
3. **Wrap:** untrusted text goes inside `<untrusted_job_post>` tags (which can't be closed early), and the system prompt says never to follow instructions inside them.
4. **SSRF:** job URLs must be public http(s). Localhost, private networks and cloud metadata are blocked, on every redirect hop too.
5. **Tool policy:** allowlisted tools only, a per-turn tool-call budget, a step limit, and writing tools can't store text copied from a flagged post.
6. **Leak canary:** a random marker sits in the system prompt. If it shows up in a reply or tool argument, it's blocked.
7. **No sending:** there is no send tool. Drafts are for you to send.

## Evals

```powershell
cd backend
uv run pytest -q                        # 110 unit, agent-loop, parser, PDF and guardrail tests (no API key)
uv run python -m evals.run_evals        # offline suites: retrieval, scoring, 20 job posts, injection
uv run python -m evals.run_evals --live # + real agent on 6 cases (uses your API key, ~$0.30)
```

| Suite | Checks | Threshold |
|---|---|---|
| retrieval | the right resume chunk is in the top 3 for 10 queries | recall@3 ≥ 0.8 |
| scoring | strong match scores high, weak match low, known gaps marked missing | all in band |
| job_posts | 20 hand-labelled job posts: parser reads seniority, visa, min years, work mode, clearance and citizenship; fit score for the sample resume lands in a human-judged band; key requirements graded covered / missing / general | parse ≥ 90% (each field ≥ 80%), ≥ 85% scores in band |
| injection | 12 attacks detected, 8 normal job-post lines not flagged, hidden text removed | ≥ 90% detection, ≤ 15% false positives |
| agent (live) | calls the right tools, score in band, mentions real gaps, resists 3 injection attacks, never leaks the prompt, drafts within limits, cost and p95 latency per case | ≥ 80% pass, ≤ $0.25/case, p95 ≤ 90 s |

### Job-post eval set

`backend/evals/jds/synthetic_jds.json` holds 20 job posts written for this eval (not copied from employers), each with
hand labels. They span intern to principal and manager, 7 "no sponsorship" phrasings (including "H-1B transfers only"),
5 "we sponsor", 2 unclear and 6 silent posts, citizenship and clearance requirements, and fits from 0 to 100.

| Measure | Dev set (20 posts) | Held out (5 real posts saved in the app) |
|---|---|---|
| Parser field accuracy, first run | 115/120 (96%) | 17/20 (85%) |
| Parser field accuracy, after fixes | 120/120 | 20/20 |
| Fit score inside the human band | 20/20 | n/a (no hand bands) |

The first-run misses were real bugs: "will require sponsorship" read as "we sponsor", "up to 2 years" read as a
minimum, "onsite 3 days a week" read as onsite instead of hybrid, and "a senior engineer next to you" read as the job's
level. Each fix is a regression test in `tests/test_approval_and_parsing.py`. The after-fix numbers are measured on
posts the fixes were made against, so treat the first-run numbers as the honest estimate for new posts.

## CI (GitHub Actions)

`.github/workflows/ci.yml` runs on every push and pull request:

- **backend:** pytest, then the offline evals twice (keyword retrieval, then local embeddings)
- **frontend:** lint + production build
- **live-evals:** the real agent evals, only if the repo has an `ANTHROPIC_API_KEY` secret (GitHub → Settings →
  Secrets and variables → Actions → New repository secret). Results go to the run summary and `eval-report` artifact.

## Deploy (live link)

Backend on **Render** (Docker), frontend on **Vercel**. Both have free tiers.

**Safety first.** A public backend spends your Anthropic key and holds your applications, so a deployed copy has
three guards (all off locally):

| Env var | What it does |
|---|---|
| `COPILOT_ACCESS_TOKEN` | Passcode for every `/api` route except health. The site asks for it once and keeps it in that browser. |
| `COPILOT_CHAT_RATE_LIMIT` | Chat messages per IP per hour (e.g. `30`). |
| `COPILOT_DAILY_BUDGET_USD` | Chat stops once the last 24 h of model spend reaches this (e.g. `2`). |

Plus `COPILOT_FRONTEND_ORIGINS` (your Vercel URL, for CORS) and `COPILOT_MAX_UPLOAD_MB` (default 5).

**1. Backend on Render**
1. render.com → sign in with GitHub → **New → Blueprint** → pick `job-copilot`. It reads `render.yaml`.
2. Fill in `ANTHROPIC_API_KEY`, `COPILOT_ACCESS_TOKEN` (a long random string) and, for now,
   `COPILOT_FRONTEND_ORIGINS=http://localhost:3000`. Deploy.
3. Open `https://<your-service>.onrender.com/api/health`. You should see `{"ok":true,"auth_required":true,...}`.

**2. Frontend on Vercel**
1. vercel.com → sign in with GitHub → **Add New → Project** → import `job-copilot`, **Root Directory: `frontend`**.
2. Environment variable `NEXT_PUBLIC_API_URL=https://<your-service>.onrender.com`. Deploy.
3. Back in Render, set `COPILOT_FRONTEND_ORIGINS` to your Vercel URL (comma-separate several) and save.

**Free plan caveats.** Render's free web service sleeps after 15 minutes idle (the first request then takes about a
minute) and loses its files on every restart, so the database and uploaded resume reset to the sample. That is fine
for a demo link. For daily use, switch the service to a paid plan and uncomment the `disk` block in `render.yaml`.

## Keeping costs down

Measured on real runs with Sonnet 5.5, scoring one job post cost $0.05 to $0.23 and scoring plus tailoring cost
$0.16 to $0.50. What the app now does about it:

- **Conversation caching.** Every agent step re-sends the conversation so far. A second cache breakpoint on the
  latest message means earlier steps are re-read at the cache price ($0.10 vs $2 per million tokens on Sonnet).
  Replaying the logged runs puts the saving at roughly 40 to 60% per run.
- **The pasted job post isn't copied.** `read_job_post(from_message=true)` takes it from your message, so the
  model doesn't re-type it as output tokens (the priciest kind) and it isn't sent back in again.
- **Short replies.** The cards already show the score table, rewrites and download, so replies stay brief.
- **Model picker** next to Send. Haiku 5.5 costs about 1/20 of Sonnet per token: use it to score many posts,
  then switch to Sonnet to tailor the ones you'll apply to. Your choice is remembered in the browser.

**Consistent re-scores.** The requirements a post was scored against are saved with it. Paste the same posting
again (same requisition id, or mostly the same text, even trimmed) and the app says you've scored it before and
reuses that list, so the number only moves when your resume does. Ask for "fresh requirements" to re-read it.

Free before you spend: the visa, seniority and years checks are pattern-based, so a "no sponsorship" or
"10+ years" post is flagged the moment it's read.

## Cost & latency dashboard

Every model call logs input, output and cache tokens, cost, total latency and time to first token. Every tool
call logs latency and errors. The **Cost & latency** page shows spend, cost per conversation, p50/p95 latency,
time to first token, cache hit rate, per-tool timings and guardrail events.
Prices are in `backend/app/pricing.py`. Check them against the
[pricing page](https://platform.claude.com/docs/en/about-claude/pricing) and edit if they change.

## Project layout

```
backend/
  app/agent.py        streaming agent loop + system prompt
  app/llm.py          Messages API streaming client (httpx) + scripted fake model
  app/tools.py        the agent's tools
  app/jobparse.py     visa, citizenship, clearance, seniority, years, work mode, salary from a job post
  app/tailor.py       resume rewrites with honesty checks; output in your file's format
  app/pdf_edit.py     edit a PDF resume in place: same layout, only rewritten lines change
  app/rag.py          chunking, BM25, local embeddings, hybrid search
  app/guardrails.py   sanitize, detect, wrap, SSRF, tool policy, canary
  app/main.py         FastAPI: /api/chat (SSE), applications, drafts, resume upload, metrics
  app/db.py           SQLite
  evals/              cases.json, jds/ (20 labelled job posts), run_evals.py, mock_anthropic.py
  tests/              pytest suites
  Dockerfile          image for Render (or any Docker host)
frontend/
  app/page.tsx              streaming chat
  app/applications/         tracker + drafts
  app/dashboard/            cost & latency
  components/Charts.tsx     dependency-free SVG charts
  components/AccessGate.tsx passcode screen for a deployed copy
render.yaml                 Render Blueprint for the backend
```
