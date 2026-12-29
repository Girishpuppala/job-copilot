"use client";

import { useEffect, useRef, useState } from "react";
import Markdown from "@/components/Markdown";
import { API, AgentEvent, Totals, downloadFile, getJSON, ms, streamChat, uploadResume, usd } from "@/lib/api";

type ToolPart = {
  kind: "tool"; id: string; name: string;
  status: "running" | "ok" | "error" | "blocked" | "rejected" | "awaiting" | "approved";
  input?: Record<string, unknown>; result?: unknown; latency?: number;
};
type ApprovalPart = { kind: "approval"; id: string; name: string; summary: string; input: Record<string, unknown>;
  decision?: "approve" | "reject" };
type Part = { kind: "text"; text: string } | ToolPart | { kind: "guard"; message: string } | ApprovalPart;
type Turn =
  | { role: "user"; text: string }
  | { role: "assistant"; parts: Part[]; totals?: Totals; error?: string; streaming: boolean; awaiting?: boolean };

type Health = { model: string; models?: string[]; demo?: boolean; api_key_set: boolean; resume: string; resume_chunks: number; retrieval: string };

type Requirement = { requirement: string; importance: string; status: string; relevance: number; evidence: string | null };
type TailorResult = {
  version_id: number; score_before: number; score_after: number; best_version_id: number; best_score: number;
  changes: { requirement: string; before: string; after: string }[];
  accepted: { chunk_id: string; before: string; after: string }[];
  rejected: { chunk_id: string; proposed: string; reason: string }[];
  still_weak: { requirement: string; status: string }[];
  download: string;
  file_type?: string;
};
type ScoreResult = { score: number; summary: Record<string, number>; missing_must_haves: string[]; requirements: Requirement[]; retrieval: string; years_of_experience?: number; keyword_match?: number | null; missing_keywords?: string[] };

// Haiku is about 20x cheaper per token than Sonnet: good for scoring many posts; Sonnet writes better rewrites.
const MODEL_LABELS: Record<string, string> = {
  "claude-haiku-5-5": "Haiku 5.5 · cheapest, for scoring",
  "claude-sonnet-5-5": "Sonnet 5.5 · best for tailoring",
  "claude-opus-5-5": "Opus 5.5 · most capable, priciest",
};
const MODEL_KEY = "copilot-model";

const EXAMPLES = [
  "Score my resume against this job post: (paste the post here)",
  "Tailor my resume for this job to the highest truthful score: (paste the post here)",
  "List my tracked applications",
  "Mark application 1 as applied",
  "Draft a short LinkedIn note to the hiring manager for that role",
];

const TOOL_LABEL: Record<string, string> = {
  read_job_post: "Reading job post",
  search_resume: "Searching resume",
  score_resume: "Scoring resume",
  get_resume_chunks: "Reading resume sections",
  record_job_details: "Recording job details",
  tailor_resume: "Tailoring resume",
  save_outreach_draft: "Saving outreach draft",
  track_application: "Updating tracker",
};

function ScoreCard({ r }: { r: ScoreResult }) {
  const tone = r.score >= 70 ? "good" : r.score >= 45 ? "warn" : "bad";
  return (
    <div>
      <div className="score">
        <span className="big">{r.score}</span>
        <span className="muted">/ 100 fit</span>
        {r.keyword_match != null && (
          <span className="badge" title="Share of the job's skill keywords found anywhere in your resume, unweighted: comparable to ATS tools like Jobscan. Fit also weights must-haves, years and partial evidence.">
            ATS keyword match {r.keyword_match}%
          </span>
        )}
        <span className={`badge ${tone}`}>{r.score >= 70 ? "Strong" : r.score >= 45 ? "Partial" : "Weak"}</span>
        <span className="muted" style={{ fontSize: 12 }}>
          {r.summary.covered} covered · {r.summary.partial} partial · {r.summary.missing} missing
          {r.summary.general ? ` · ${r.summary.general} not scored` : ""}{r.years_of_experience != null ? ` · ${r.years_of_experience} yrs experience` : ""} · {r.retrieval}
        </span>
      </div>
      {r.missing_keywords && r.missing_keywords.length > 0 && (
        <div className="meta" style={{ marginTop: 0 }}>Keywords not on your resume: {r.missing_keywords.join(", ")}</div>
      )}
      <table className="reqs">
        <tbody>
          {r.requirements.map((q, i) => (
            <tr key={i}>
              <td><span className={`badge ${q.status === "covered" ? "good" : q.status === "partial" ? "warn" : q.status === "general" ? "" : "bad"}`}
                title={q.status === "general" ? "Soft or generic requirement: not scored" : undefined}>
                {q.status === "covered" ? "✓" : q.status === "partial" ? "~" : q.status === "general" ? "–" : "✗"} {q.status === "general" ? "not scored" : q.status}</span></td>
              <td>{q.requirement} {q.importance === "must" ? <span className="muted">(must)</span> : <span className="muted">(nice)</span>}</td>
              <td className="muted">{q.evidence ? q.evidence.slice(0, 120) + (q.evidence.length > 120 ? "…" : "") : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TailorCard({ r }: { r: TailorResult }) {
  const up = r.score_after - r.score_before;
  return (
    <div style={{ padding: "4px 10px 8px" }}>
      <div className="score">
        <span className="muted">Match</span>
        <span className="big">{r.score_before}</span><span className="muted">→</span>
        <span className="big">{r.score_after}</span>
        <span className={`badge ${up > 0 ? "good" : ""}`}>{up > 0 ? `+${up}` : "no change"}</span>
        <button className="btn" onClick={() => downloadFile(r.download, `resume_v${r.version_id}.${r.file_type ?? "docx"}`)} style={{ marginLeft: "auto" }}>
          Download .{r.file_type ?? "docx"} (v{r.version_id})
        </button>
        <a href="#" onClick={(e) => { e.preventDefault(); downloadFile(`${r.download}?fmt=md`, `resume_v${r.version_id}.md`); }} style={{ fontSize: 13 }}>.md</a>
      </div>
      {r.best_version_id !== r.version_id && (
        <div className="guard">Best so far is v{r.best_version_id} ({r.best_score}). <a href="#" onClick={(e) => { e.preventDefault(); downloadFile(`/api/resume-versions/${r.best_version_id}/download`, `resume_v${r.best_version_id}.${r.file_type ?? "docx"}`); }}>Download it</a></div>
      )}
      {r.changes.length > 0 && (
        <div className="meta" style={{ marginTop: 0 }}>
          {r.changes.map((c) => <span key={c.requirement} className="badge good">{c.requirement}: {c.before} → {c.after}</span>)}
        </div>
      )}
      {r.accepted.length > 0 && <h3 style={{ fontSize: 13, margin: "10px 0 4px" }}>Rewrites ({r.accepted.length})</h3>}
      {r.accepted.map((a) => (
        <div key={a.chunk_id} className="diff">
          <div className="del">{a.before}</div>
          <div className="add">{a.after}</div>
        </div>
      ))}
      {r.rejected.length > 0 && <h3 style={{ fontSize: 13, margin: "10px 0 4px" }}>Not used ({r.rejected.length}): failed the honesty check or did not fit the layout</h3>}
      {r.rejected.map((x) => (
        <div key={x.chunk_id} className="guard">🛡 <span className="mono">{x.chunk_id}</span>: {x.reason}
          <div className="muted" style={{ fontSize: 12 }}>{x.proposed}</div></div>
      ))}
      {r.still_weak.length > 0 && (
        <div className="meta">Still not covered: {r.still_weak.map((w) => `${w.requirement} (${w.status})`).join(" · ")}</div>
      )}
    </div>
  );
}

function ToolView({ p }: { p: ToolPart }) {
  const icon = { running: "⏳", ok: "✓", blocked: "🛡", rejected: "↩", awaiting: "✋", approved: "✓", error: "✗" }[p.status];
  const tone = p.status === "ok" ? "good" : p.status === "running" ? "" : p.status === "blocked" ? "warn" : "bad";
  const score = p.name === "score_resume" && p.status === "ok" ? (p.result as ScoreResult) : null;
  const tailored = p.name === "tailor_resume" && p.status === "ok" ? (p.result as TailorResult) : null;
  const flags = p.name === "read_job_post" && p.status === "ok" ? (p.result as { guardrail_flags: string[] }).guardrail_flags : [];
  const job = p.name === "record_job_details" && p.status === "ok"
    ? (p.result as { details: { title?: string; company?: string; seniority?: string; work_mode?: string; salary?: string;
        min_years?: number; visa: { status: string; quote?: string } }; warnings: string[] }) : null;
  return (
    <details className="tool" open={!!score || !!tailored || !!job}>
      <summary>
        <span className={`badge ${tone}`}>{icon} {p.status === "awaiting" ? "needs your OK" : p.status}</span>
        <strong>{TOOL_LABEL[p.name] ?? p.name}</strong>
        <span className="mono muted">{p.name}</span>
        {p.latency != null && <span className="muted">{ms(p.latency)}</span>}
        {flags.length > 0 && <span className="badge warn">⚠ {flags.length} injection flag{flags.length > 1 ? "s" : ""}</span>}
      </summary>
      {score && <div style={{ padding: "4px 10px 8px" }}><ScoreCard r={score} /></div>}
      {tailored && <TailorCard r={tailored} />}
      {job && (
        <div style={{ padding: "4px 10px 8px" }}>
          <div className="meta" style={{ marginTop: 0 }}>
            {job.details.seniority && <span className="badge">{job.details.seniority}</span>}
            {job.details.work_mode && <span className="badge">{job.details.work_mode}</span>}
            {job.details.salary && <span className="badge">{job.details.salary}</span>}
            {job.details.min_years != null && <span className="badge">{job.details.min_years}+ yrs</span>}
            <span className={`badge ${job.details.visa.status === "sponsors" ? "good" : job.details.visa.status === "no_sponsorship" ? "bad" : "warn"}`}>
              visa: {job.details.visa.status.replace("_", " ")}</span>
          </div>
          {job.details.visa.quote && <div className="muted" style={{ fontSize: 12 }}>“{job.details.visa.quote}”</div>}
          {job.warnings.map((w) => <div key={w} className="guard" style={{ borderLeftColor: "var(--critical)" }}>⚠ {w}</div>)}
        </div>
      )}
      {flags.length > 0 && <div className="guard" style={{ margin: "0 10px 8px" }}>Guardrails flagged this post: {flags.join("; ")}. It&apos;s treated as data only.</div>}
      {p.status !== "running" && (
        <details className="raw">
          <summary>Raw input and result</summary>
          <pre>{"input: " + JSON.stringify(p.input ?? {}, null, 2).slice(0, 1500)}{"\n\nresult: " +
            (typeof p.result === "string" ? p.result : JSON.stringify(p.result, null, 2) ?? "").slice(0, 3000)}</pre>
        </details>
      )}
    </details>
  );
}

export default function ChatPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  // Read once on the client; the picker only renders after /api/health loads, so no hydration mismatch.
  const [model, setModel] = useState<string>(() => {
    try { return localStorage.getItem(MODEL_KEY) ?? ""; } catch { return ""; }
  });
  function chooseModel(m: string) {
    setModel(m);
    try { localStorage.setItem(MODEL_KEY, m); } catch { /* storage unavailable */ }
  }
  const endRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    getJSON<Health>("/api/health").then(setHealth).catch(() =>
      setHealthError(`Can't reach the backend at ${API}. Start it with: cd backend && uv run uvicorn app.main:app --reload`));
  }, []);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns]);

  // Apply one streamed event to the last (assistant) turn.
  function apply(e: AgentEvent) {
    if (e.type === "conversation") { setConversationId(e.conversation_id); return; }
    setTurns((prev) => {
      const turns = [...prev];
      const last = turns[turns.length - 1];
      if (!last || last.role !== "assistant") return prev;
      const parts = [...last.parts];
      const turn = { ...last, parts };
      if (e.type === "text") {
        const tail = parts[parts.length - 1];
        if (tail && tail.kind === "text") parts[parts.length - 1] = { ...tail, text: tail.text + e.delta };
        else parts.push({ kind: "text", text: e.delta });
      } else if (e.type === "tool_start") {
        parts.push({ kind: "tool", id: e.id, name: e.name, status: "running" });
      } else if (e.type === "tool_result") {
        const i = parts.findIndex((p) => p.kind === "tool" && p.id === e.id);
        const done: ToolPart = { kind: "tool", id: e.id, name: e.name, input: e.input, result: e.result, latency: e.latency_ms,
          status: e.blocked ? "blocked" : e.rejected ? "rejected" : e.ok ? "ok" : "error" };
        if (i >= 0) parts[i] = done; else parts.push(done);
      } else if (e.type === "approval_request") {
        const i = parts.findIndex((p) => p.kind === "tool" && p.id === e.id);
        if (i >= 0) parts[i] = { ...(parts[i] as ToolPart), status: "awaiting", input: e.input };
        parts.push({ kind: "approval", id: e.id, name: e.name, summary: e.summary, input: e.input });
      } else if (e.type === "awaiting_approval") {
        turn.streaming = false; turn.awaiting = true; turn.totals = e.totals;
      } else if (e.type === "guardrail") {
        parts.push({ kind: "guard", message: e.message });
      } else if (e.type === "done") {
        turn.totals = e.totals; turn.streaming = false;
      } else if (e.type === "error") {
        turn.error = e.message; turn.streaming = false;
      }
      turns[turns.length - 1] = turn;
      return turns;
    });
  }

  async function send(text: string, approvals?: Record<string, "approve" | "reject">) {
    const msg = text.trim();
    if ((!msg && !approvals) || busy) return;
    setInput("");
    setBusy(true);
    setTurns((t) => [...t.map((x) => (x.role === "assistant" ? { ...x, awaiting: false } : x)),
      ...(msg ? [{ role: "user" as const, text: msg }] : []), { role: "assistant" as const, parts: [], streaming: true }]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      await streamChat(msg || null, conversationId, apply, ctrl.signal, approvals, model);
    } catch (err) {
      if ((err as Error).name !== "AbortError") apply({ type: "error", message: (err as Error).message });
      else apply({ type: "error", message: "Stopped." });
    } finally {
      setBusy(false);
      setTurns((t) => t.map((x, i) => (i === t.length - 1 && x.role === "assistant" ? { ...x, streaming: false } : x)));
    }
  }

  // Record a decision on an approval card; once every card in that turn is decided, send them together.
  function decide(turnIndex: number, id: string, decision: "approve" | "reject" | "all") {
    const turn = turns[turnIndex];
    if (!turn || turn.role !== "assistant") return;
    const decided = (p: ApprovalPart) => (decision === "all" ? !p.decision : p.id === id);
    const value = decision === "all" ? "approve" as const : decision;
    const changed = new Set(turn.parts.filter((p): p is ApprovalPart => p.kind === "approval" && decided(p)).map((p) => p.id));
    const parts = turn.parts.map((p) =>
      p.kind === "approval" && changed.has(p.id) ? { ...p, decision: value } :
      p.kind === "tool" && changed.has(p.id) ? { ...p, status: value === "approve" ? "approved" as const : "rejected" as const } : p);
    setTurns((t) => t.map((x, i) => (i === turnIndex ? { ...turn, parts } : x)));
    const cards = parts.filter((p): p is ApprovalPart => p.kind === "approval");
    if (cards.every((c) => c.decision)) {
      send("", Object.fromEntries(cards.map((c) => [c.id, c.decision as "approve" | "reject"])));
    }
  }

  async function upload(file: File) {
    setUploadMsg("Indexing…");
    let body;
    try { body = await uploadResume(file); } catch (err) { setUploadMsg(err instanceof Error ? err.message : "Upload failed"); return; }
    setUploadMsg(`Using ${body.resume} (${body.chunks} chunks, ${body.retrieval})`);
    getJSON<Health>("/api/health").then(setHealth).catch(() => {});
  }

  return (
    <div className="chat">
      <div className="messages">
        <div className="card" style={{ display: "flex", gap: 14, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ flex: 1, minWidth: 260 }}>
            <h1 style={{ margin: 0 }}>Job Copilot</h1>
            <div className="muted" style={{ fontSize: 13 }}>
              Paste a job post or URL. I check the role (visa, level, years), score your resume, tailor it in your own layout, draft outreach and track it, and I ask before changing anything.
            </div>
            {health && (
              <div className="meta">
                <span>Model: <span className="mono">{health.model}</span></span>
                <span>Resume: {health.resume} ({health.resume_chunks} chunks)</span>
                <span>Retrieval: {health.retrieval}</span>
                {!health.api_key_set && <span className="badge bad">API key missing: add it to backend/.env</span>}
              </div>
            )}
            {healthError && <div className="guard" style={{ borderLeftColor: "var(--critical)" }}>{healthError}</div>}
            {uploadMsg && <div className="meta">{uploadMsg}</div>}
          </div>
          {!health?.demo && (
            <label className="btn" style={{ background: "var(--surface-2)", color: "var(--text-primary)", border: "1px solid var(--border)" }}>
              Upload resume
              <input type="file" accept=".pdf,.docx,.md,.txt" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            </label>
          )}
        </div>
        {health?.demo && (
          <div className="guard" role="note" style={{ marginTop: 0 }}>
            <strong>Live demo.</strong> It runs on a made-up sample resume with Claude Haiku, and anything you add is
            visible to other visitors and cleared when the server restarts. To use your own resume, run your own copy:{" "}
            <a href="https://github.com/Girishpuppala/job-copilot" target="_blank" rel="noreferrer">github.com/Girishpuppala/job-copilot</a>.
            Paste any job post, or try the sample one below.
          </div>
        )}

        {turns.length === 0 && (
          <div className="chips">
            <button className="primary-chip" disabled={busy} onClick={async () => {
              try {
                const { text } = await getJSON<{ text: string }>("/api/sample-job");
                send(`Score my resume for this job, then tailor it to the highest truthful score:\n${text}`);
              } catch (err) { setUploadMsg(err instanceof Error ? err.message : "Couldn't load the sample job"); }
            }}>▶ Try it with a sample job post</button>
            {EXAMPLES.map((x) => <button key={x} onClick={() => setInput(x)}>{x}</button>)}
          </div>
        )}

        {turns.map((t, i) =>
          t.role === "user" ? (
            <div key={i} className="msg user">{t.text}</div>
          ) : (
            <div key={i} className="msg assistant">
              <div className="bubble">
                {t.parts.map((p, j) =>
                  p.kind === "text" ? <Markdown key={j} text={p.text} /> :
                  p.kind === "tool" ? <ToolView key={j} p={p} /> :
                  p.kind === "approval" ? (
                    <div key={j} className="approval">
                      <div><strong>Needs your OK:</strong> {p.summary}</div>
                      {p.name === "save_outreach_draft" && typeof p.input.body === "string" && (
                        <div className="muted" style={{ whiteSpace: "pre-wrap", fontSize: 13, margin: "6px 0" }}>{p.input.body}</div>
                      )}
                      {p.decision ? <span className={`badge ${p.decision === "approve" ? "good" : ""}`}>{p.decision === "approve" ? "Approved" : "Rejected"}</span> : (
                        <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                          <button onClick={() => decide(i, p.id, "approve")} disabled={busy}>Approve</button>
                          <button className="secondary" onClick={() => decide(i, p.id, "reject")} disabled={busy}>Reject</button>
                        </div>
                      )}
                    </div>
                  ) :
                  <div key={j} className="guard">🛡 {p.message}</div>)}
                {t.awaiting && t.parts.filter((p) => p.kind === "approval" && !p.decision).length > 1 && (
                  <button className="secondary" style={{ marginTop: 6 }} onClick={() => decide(i, "", "all")} disabled={busy}>Approve all</button>
                )}
                {t.streaming && <span className="cursor muted">{t.parts.length === 0 ? "Thinking" : ""}</span>}
                {t.error && <div className="guard" style={{ borderLeftColor: "var(--critical)" }}>⚠ {t.error}</div>}
                {t.totals && (
                  <div className="meta">
                    <span>{t.totals.steps} model call{t.totals.steps > 1 ? "s" : ""}</span>
                    <span>{t.totals.tool_calls} tool call{t.totals.tool_calls === 1 ? "" : "s"}</span>
                    <span>{(t.totals.input_tokens + t.totals.output_tokens).toLocaleString()} tokens</span>
                    <span>{usd(t.totals.cost_usd)}</span>
                    <span>{ms(t.totals.latency_ms)}</span>
                    {t.totals.blocked > 0 && <span className="badge warn">🛡 {t.totals.blocked} blocked</span>}
                  </div>
                )}
              </div>
            </div>
          ),
        )}
        <div ref={endRef} />
      </div>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
        <textarea
          value={input}
          placeholder="Paste a job post or URL, or ask about your applications… (Enter to send, Shift+Enter for a new line)"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }}
        />
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {health?.models && health.models.length > 1 && (
            <select aria-label="Model" value={model || health.model} disabled={busy}
                    onChange={(e) => chooseModel(e.target.value)} style={{ fontSize: 12, maxWidth: 230 }}>
              {health.models.map((m) => <option key={m} value={m}>{MODEL_LABELS[m] ?? m}</option>)}
            </select>
          )}
          {busy ? <button type="button" className="secondary" onClick={() => abortRef.current?.abort()}>Stop</button>
                : <button type="submit" disabled={!input.trim()}>Send</button>}
          <button type="button" className="secondary" disabled={busy} onClick={() => { setTurns([]); setConversationId(null); }}>New</button>
        </div>
      </form>
    </div>
  );
}
