"use client";

import { useCallback, useEffect, useState } from "react";
import { downloadFile, getJSON, sendJSON } from "@/lib/api";

type Application = {
  id: number; company: string; role: string; status: string; url: string | null;
  match_score: number | null; notes: string | null; updated: number;
  seniority?: string | null; visa?: string | null; work_mode?: string | null;
};
type Version = { id: number; created: number; job_id: number | null; base_source: string; score_before: number; score_after: number };
type Draft = { id: number; created: number; channel: string; recipient: string | null; subject: string | null; body: string; flags: string };

const STATUSES = ["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"];

export default function ApplicationsPage() {
  const [apps, setApps] = useState<Application[]>([]);
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [versions, setVersions] = useState<Version[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ company: "", role: "", url: "" });
  const [copied, setCopied] = useState<number | null>(null);

  const load = useCallback(() => {
    Promise.all([getJSON<Application[]>("/api/applications"), getJSON<Draft[]>("/api/drafts"),
                 getJSON<Version[]>("/api/resume-versions")])
      .then(([a, d, v]) => { setApps(a); setDrafts(d); setVersions(v); setError(null); })
      .catch((e) => setError(String(e)));
  }, []);
  useEffect(() => { load(); }, [load]);

  async function setStatus(id: number, status: string) {
    await sendJSON(`/api/applications/${id}`, "PATCH", { status });
    load();
  }
  async function add(e: React.FormEvent) {
    e.preventDefault();
    if (!form.company || !form.role) return;
    await sendJSON("/api/applications", "POST", { ...form, url: form.url || null });
    setForm({ company: "", role: "", url: "" });
    load();
  }

  const counts = STATUSES.map((s) => [s, apps.filter((a) => a.status === s).length] as const);

  return (
    <div className="grid">
      <h1>Applications</h1>
      {error && <div className="guard" style={{ borderLeftColor: "var(--critical)" }}>Can&apos;t load: {error}</div>}

      <div className="grid tiles">
        {counts.map(([s, n]) => (
          <div key={s} className="card tile"><div className="label">{s}</div><div className="value">{n}</div></div>
        ))}
      </div>

      <div className="card">
        <form onSubmit={add} style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
          <input placeholder="Company" value={form.company} onChange={(e) => setForm({ ...form, company: e.target.value })} />
          <input placeholder="Role" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })} />
          <input placeholder="Job URL (optional)" value={form.url} onChange={(e) => setForm({ ...form, url: e.target.value })} style={{ flex: 1, minWidth: 200 }} />
          <button type="submit">Add</button>
        </form>
        {apps.length === 0 ? <p className="muted">No applications yet. Ask the copilot to track one, or add it here.</p> : (
          <table>
            <thead><tr><th>#</th><th>Company</th><th>Role</th><th className="num">Match</th><th>Level</th><th>Visa</th><th>Status</th><th>Notes</th><th>Updated</th></tr></thead>
            <tbody>
              {apps.map((a) => (
                <tr key={a.id}>
                  <td className="muted">{a.id}</td>
                  <td>{a.url ? <a href={a.url} target="_blank" rel="noreferrer noopener">{a.company}</a> : a.company}</td>
                  <td>{a.role}</td>
                  <td className="num">{a.match_score ?? "—"}</td>
                  <td className="muted">{a.seniority && a.seniority !== "unknown" ? a.seniority : "—"}{a.work_mode ? ` · ${a.work_mode}` : ""}</td>
                  <td>{a.visa ? <span className={`badge ${a.visa === "sponsors" ? "good" : a.visa === "no_sponsorship" ? "bad" : ""}`}>
                    {a.visa.replace("_", " ")}</span> : "—"}</td>
                  <td>
                    <select value={a.status} onChange={(e) => setStatus(a.id, e.target.value)} aria-label={`Status for ${a.company}`}>
                      {STATUSES.map((s) => <option key={s}>{s}</option>)}
                    </select>
                  </td>
                  <td className="muted" style={{ maxWidth: 260 }}>{a.notes ?? ""}</td>
                  <td className="muted">{new Date(a.updated * 1000).toLocaleDateString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h2>Tailored resumes</h2>
        {versions.length === 0 ? <p className="muted">None yet. Ask the copilot to tailor your resume for a job.</p> : (
          <table>
            <thead><tr><th>Version</th><th>Job</th><th className="num">Before</th><th className="num">After</th><th>Created</th><th>Download</th></tr></thead>
            <tbody>{versions.map((v) => {
              const app = apps.find((a) => v.job_id != null && (a as Application & { job_id?: number }).job_id === v.job_id);
              return (
                <tr key={v.id}>
                  <td>v{v.id}</td>
                  <td>{app ? `${app.company} — ${app.role}` : v.job_id ? `job ${v.job_id}` : "—"}</td>
                  <td className="num">{v.score_before}</td>
                  <td className="num"><strong>{v.score_after}</strong></td>
                  <td className="muted">{new Date(v.created * 1000).toLocaleString()}</td>
                  <td><a href="#" onClick={(e) => { e.preventDefault(); downloadFile(`/api/resume-versions/${v.id}/download`, `resume_v${v.id}.docx`); }}>.docx</a> · <a href="#" onClick={(e) => { e.preventDefault(); downloadFile(`/api/resume-versions/${v.id}/download?fmt=md`, `resume_v${v.id}.md`); }}>.md</a></td>
                </tr>
              );
            })}</tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h2>Outreach drafts</h2>
        <p className="muted" style={{ marginTop: 0, fontSize: 13 }}>Drafts are never sent automatically. Copy one and send it yourself.</p>
        {drafts.length === 0 ? <p className="muted">No drafts yet.</p> : drafts.map((d) => {
          const flags: string[] = JSON.parse(d.flags || "[]");
          return (
            <div key={d.id} className="card" style={{ marginBottom: 10, background: "var(--surface-2)" }}>
              <div className="meta" style={{ marginTop: 0 }}>
                <span className="badge">{d.channel}</span>
                {d.recipient && <span>To: {d.recipient}</span>}
                <span>{new Date(d.created * 1000).toLocaleString()}</span>
                {flags.map((f) => <span key={f} className="badge warn">⚠ {f}</span>)}
              </div>
              {d.subject && <p style={{ margin: "8px 0 4px" }}><strong>{d.subject}</strong></p>}
              <p style={{ whiteSpace: "pre-wrap", margin: "6px 0" }}>{d.body}</p>
              <button className="secondary" onClick={() => {
                navigator.clipboard.writeText((d.subject ? `Subject: ${d.subject}\n\n` : "") + d.body);
                setCopied(d.id); setTimeout(() => setCopied(null), 1500);
              }}>{copied === d.id ? "Copied" : "Copy"}</button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
