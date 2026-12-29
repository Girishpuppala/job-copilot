# Job Copilot

[![CI](https://github.com/Girishpuppala/job-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Girishpuppala/job-copilot/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/Live_demo-job--copilot-2ea44f)](https://job-copilot-ten-kappa.vercel.app)

**▶ Try it: [job-copilot-ten-kappa.vercel.app](https://job-copilot-ten-kappa.vercel.app)**, then click
**Try it with a sample job post**. The demo uses a made-up sample resume and Claude Haiku; the first visit can take
about a minute while the free server wakes up.

https://github.com/user-attachments/assets/3b23bb0d-5d14-43c5-82f2-be87fd1fde05

🎬 **90-second walkthrough, with narration** (turn the sound on): the real app recorded live, with the AI's wording
from the built-in offline mock model ([`evals/mock_anthropic.py`](backend/evals/mock_anthropic.py)). The public demo runs on Claude Haiku.

**An AI agent for job hunting that does the work, not just answers questions.** Paste a job post or link and it
checks the role (visa sponsorship, level, years), scores your resume requirement by requirement, rewrites your
resume **inside your own PDF or Word file** without inventing anything, drafts outreach and tracks the application.
It asks before it changes anything.

Built from scratch: a hand-written, streaming tool-calling loop over the Claude Messages API (no agent framework,
no SDK), a FastAPI backend and a Next.js UI, with evals in CI.

## Highlights

- **A real agent loop.** The model chooses among 8 tools step by step (read post → record facts → score → read
  resume → tailor → draft → track), with a step limit and a per-turn tool budget. No framework hides the loop:
  it's ~300 lines in `backend/app/agent.py`.
- **Human in the loop.** Tracker changes and outreach drafts pause for **Approve / Reject**. A new message instead
  of an answer counts as "no".
- **Honest tailoring.** Code checks reject rewrites that add skills you don't have, move a skill to another job,
  invent numbers or names, or touch contact and education lines, so the "after" score is the best your real
  experience supports.
- **Your layout, kept.** A PDF comes back as the same PDF with only the rewritten lines changed (same font, size,
  position, justification, bullets and links); rewrites must fit the original lines or are sent back to shorten.
- **Built for untrusted input.** Job posts come from strangers: hidden-text stripping, injection detection,
  `<untrusted>` wrapping, SSRF-safe fetching, a prompt-leak canary, and no send tool at all.
- **Measured, not vibes.** 121 tests and 4 eval suites run on every push. On 20 hand-labelled job posts the
  parser read 96% of fields right on its first run (85% on 5 real posts it hadn't seen).
- **Cost-aware.** On the live demo, a full run (read the post, score, two tailoring rounds) took 6 model calls and
  cost **$0.004** on Haiku. Every model call logs tokens, cost and latency. Conversation caching, a model picker
  (Haiku is ~1/20 of Sonnet) and saved requirements for consistent re-scores keep it cheap and stable.

| Score, then tailor | Tracker | Cost & latency |
|---|---|---|
| ![Tailoring: before → after score, rewrites, and a rewrite rejected by the honesty check](docs/screenshots/3-tailor.png) | ![Applications tracker with level, visa, tailored resumes and drafts](docs/screenshots/4-applications.png) | ![Cost and latency dashboard](docs/screenshots/5-dashboard.png) |

*Screenshots use the sample resume and the offline mock API (`backend/evals/mock_anthropic.py`), so no real data
or API calls are involved.*

## How it works

```
 Next.js UI (:3000)                       FastAPI backend (:8000)                        Claude API
 ┌───────────────────────┐   SSE stream   ┌───────────────────────────────────────┐  SSE  ┌────────┐
 │ Chat + approval cards │◄───────────────│ Agent loop ── guardrails ── 8 tools   │◄─────►│ Claude │
 │ Applications tracker  │  REST          │   │  pauses for approval      │       │       └────────┘
 │ Cost & latency        │───────────────►│   ▼ metrics (SQLite)          ▼       │
 └───────────────────────┘                │ llm_calls · tool_calls     resume RAG │
                                          │ guardrail_events     (BM25+embeddings)│
                                          └───────────────────────────────────────┘
```

| Tool the agent can call | What it does |
|---|---|
| `read_job_post` | Saves a post pasted in the chat (`from_message`, so the model doesn't re-type it) or fetches a public URL. Strips hidden HTML and invisible characters, flags injection attempts, and recognises a posting it has seen before. |
| `record_job_details` | Structured facts: title, company, level, work mode, salary, years, visa. A visa claim must quote the post word for word; a "we don't sponsor" in the post always wins. |
| `score_resume` | The model lists the requirements and keywords; code retrieves evidence for each and grades it covered / partial / missing, checks years against your job dates, and computes the score, so it's testable. |
| `search_resume` | Hybrid retrieval over your resume (one chunk per bullet): BM25 + local `bge-small` embeddings, merged with reciprocal-rank fusion. |
| `get_resume_chunks` | Your resume's bullets with ids, which ones may be rewritten, and how much room each has in your PDF. |
| `tailor_resume` | Rewrites bullets for one job, re-scores with the same scorer (before → after), keeps the best version across rounds, and writes it in your file's own format. |
| `save_outreach_draft` | Saves an email or LinkedIn draft (needs approval; word limits enforced). **Nothing is ever sent.** |
| `track_application` | Add / update / list applications (saved → applied → interviewing → offer / rejected); changes need approval. |

## Run it locally

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and Node.js 20+.

```bash
git clone https://github.com/Girishpuppala/job-copilot.git
cd job-copilot
cp backend/.env.example backend/.env            # put your ANTHROPIC_API_KEY in backend/.env
cp frontend/.env.example frontend/.env.local

cd backend && uv sync && uv run uvicorn app.main:app --reload --port 8000     # terminal 1
cd frontend && npm install && npm run dev                                     # terminal 2
```

On Windows, `.\start.ps1` does all of that and opens both windows (it reads the backend port from
`frontend\.env.local`, so change it there if 8000 is taken).

Open http://localhost:3000 and upload your resume (PDF, DOCX, MD or TXT), or try it with the sample resume.

**No API key?** Run the mock Claude API and point the backend at it; the whole UI works with scripted answers:

```bash
cd backend
uv run uvicorn evals.mock_anthropic:app --port 8787                          # terminal 1
ANTHROPIC_API_URL=http://127.0.0.1:8787/v1/messages ANTHROPIC_API_KEY=mock \
  uv run uvicorn app.main:app --port 8000                                     # terminal 2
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
font, such as Calibri, the rewritten lines can look slightly different, so upload the Word file for those.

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
uv run pytest -q                        # 121 unit, agent-loop, parser, PDF and guardrail tests (no API key)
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

The live demo runs this way: frontend at [job-copilot-ten-kappa.vercel.app](https://job-copilot-ten-kappa.vercel.app),
backend on Render in demo mode. To deploy your own copy:

Backend on **Render** (Docker), frontend on **Vercel**. Both have free tiers. A public backend spends your
Anthropic key, so pick a mode:

| | Public demo (default in `render.yaml`) | Private copy |
|---|---|---|
| For | a link on your resume | your own job search |
| Resume | the sample resume; uploads refused | yours |
| Model | Claude Haiku only | any |
| Access | open, 10 messages per visitor per hour, $1/day cap | passcode required |
| Set | `COPILOT_DEMO_MODE=1` | `COPILOT_DEMO_MODE=0` + `COPILOT_ACCESS_TOKEN` |

The demo shows a banner explaining all this and a **Try it with a sample job post** button that runs the
whole flow in one click. Everything a visitor adds is shared with other visitors and cleared on restart.

| Env var | What it does |
|---|---|
| `COPILOT_DEMO_MODE` | `1`: sample resume only, no uploads, Haiku by default, demo banner |
| `COPILOT_ALLOWED_MODELS` | comma-separated models visitors may pick (demo default: `claude-haiku-5-5`) |
| `COPILOT_ACCESS_TOKEN` | passcode for every `/api` route except health; the site asks for it once |
| `COPILOT_CHAT_RATE_LIMIT` | chat messages per IP per hour |
| `COPILOT_DAILY_BUDGET_USD` | chat stops once the last 24 h of model spend reaches this |
| `COPILOT_FRONTEND_ORIGINS` | your Vercel URL(s), for CORS |

**1. Backend on Render**
1. render.com → sign in with GitHub → **New → Blueprint** → pick `job-copilot`. It reads `render.yaml`.
2. Fill in `ANTHROPIC_API_KEY` and, for now, `COPILOT_FRONTEND_ORIGINS=http://localhost:3000`. Deploy.
3. Open `https://<your-service>.onrender.com/api/health`. You should see `{"ok":true,..."demo":true}`.

**2. Frontend on Vercel**
1. vercel.com → sign in with GitHub → **Add New → Project** → import `job-copilot`, **Root Directory: `frontend`**.
2. Environment variable `NEXT_PUBLIC_API_URL=https://<your-service>.onrender.com`, then deploy. (It's read at
   build time, so redeploy if you change it.)
3. Back in Render, set `COPILOT_FRONTEND_ORIGINS` to your Vercel URL (comma-separate several) and save.

**Free plan caveats.** Render's free web service sleeps after 15 minutes idle (the first request then takes about a
minute) and loses its files on every restart. That suits a demo. For a private copy you use daily, switch to a paid
plan and uncomment the `disk` block in `render.yaml`, or simply run it on your own computer.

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

## Limitations

- **One user per server.** It's built as a personal tool: one resume, one tracker, chat history kept in memory.
- **Requirements come from the model.** Scores are computed by code, but the requirement list is extracted by the
  model, so two different reads of a post can score differently. A posting's list is saved and reused on re-scores.
- **PDF fonts.** Rewritten lines reuse the PDF's own font when it has the letters needed; otherwise they use a
  Times New Roman / Arial look-alike. Two-column PDFs may not be editable in place (edits are refused, not lost).
- **Free hosting forgets.** On Render's free plan the database resets on restart (see Deploy).

## What's next

- **LangGraph version of the agent loop:** typed state and a checkpoint for the approval pause, measured against the
  hand-written loop on the same evals and cost numbers.
- **More real job posts in the evals:** grow the held-out set beyond 5 posts, since first-run accuracy on new posts
  (85%) is the number that matters.
- **More than one user:** sign-in, Postgres instead of SQLite, and chat history that survives a restart.
- **WhatsApp intake:** forward a job post from a WhatsApp group and get the score back, with a Gmail draft saved
  (drafts only, never sent automatically).
- **Two-column PDF resumes:** edit them in place instead of refusing.

## License

[GNU AGPL v3](LICENSE). PDF editing uses [PyMuPDF](https://pymupdf.readthedocs.io/), which is AGPL-licensed, so
anyone who runs a modified version of this as a public service must share its source. The bundled Liberation fonts
are under the SIL Open Font License (`backend/app/fonts/LICENSE-Liberation.txt`).
