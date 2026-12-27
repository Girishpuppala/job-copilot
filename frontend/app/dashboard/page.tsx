"use client";

import { useCallback, useEffect, useState } from "react";
import { BarChart, LineChart } from "@/components/Charts";
import { getJSON, ms, usd } from "@/lib/api";

type Metrics = {
  window_hours: number;
  totals: { llm_calls: number; conversations: number; cost_usd: number; input_tokens: number; output_tokens: number;
    cache_read_tokens: number; cache_hit_rate: number | null; unknown_price_calls: number; guardrail_events: number };
  latency: { llm_p50_ms: number | null; llm_p95_ms: number | null; ttft_p50_ms: number | null; ttft_p95_ms: number | null };
  calls: { ts: number; conversation_id: string; step: number; model: string; input_tokens: number; output_tokens: number;
    cache_read_tokens: number; cost_usd: number; latency_ms: number; ttft_ms: number | null; stop_reason: string }[];
  conversations: { conversation_id: string; start: number; calls: number; cost_usd: number; latency_ms: number; tokens: number }[];
  tools: { name: string; calls: number; errors: number; blocked: number; p50_ms: number | null; p95_ms: number | null }[];
  guardrails: { ts: number; kind: string; detail: string }[];
};

const WINDOWS = [{ h: 24, label: "24 hours" }, { h: 24 * 7, label: "7 days" }, { h: 24 * 30, label: "30 days" }];

export default function Dashboard() {
  const [hours, setHours] = useState(24 * 7);
  const [m, setM] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);

  const load = useCallback(() => {
    getJSON<Metrics>(`/api/metrics?hours=${hours}`).then((d) => { setM(d); setError(null); }).catch((e) => setError(String(e)));
  }, [hours]);
  useEffect(() => { load(); const t = setInterval(load, 10_000); return () => clearInterval(t); }, [load]);

  const t = m?.totals;
  const perTurn = m && m.conversations.length ? m.totals.cost_usd / m.conversations.length : null;
  const convs = (m?.conversations ?? []).slice(0, 20).reverse();
  const calls = (m?.calls ?? []).slice(-60);

  return (
    <div className="grid">
      <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <h1 style={{ margin: 0, flex: 1 }}>Cost &amp; latency</h1>
        <label className="muted" style={{ fontSize: 13 }}>Window{" "}
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            {WINDOWS.map((w) => <option key={w.h} value={w.h}>{w.label}</option>)}
          </select>
        </label>
        <button className="secondary" onClick={load}>Refresh</button>
      </div>
      {error && <div className="guard" style={{ borderLeftColor: "var(--critical)" }}>Can&apos;t load metrics: {error}</div>}

      <div className="grid tiles">
        <div className="card tile"><div className="label">Spend</div><div className="value">{usd(t?.cost_usd)}</div>
          <div className="sub">{t?.llm_calls ?? 0} model calls{t?.unknown_price_calls ? ` · ${t.unknown_price_calls} unpriced` : ""}</div></div>
        <div className="card tile"><div className="label">Avg cost / conversation</div><div className="value">{usd(perTurn)}</div>
          <div className="sub">{t?.conversations ?? 0} conversations</div></div>
        <div className="card tile"><div className="label">Model latency p50 / p95</div><div className="value">{ms(m?.latency.llm_p50_ms)}</div>
          <div className="sub">p95 {ms(m?.latency.llm_p95_ms)}</div></div>
        <div className="card tile"><div className="label">Time to first token p50</div><div className="value">{ms(m?.latency.ttft_p50_ms)}</div>
          <div className="sub">p95 {ms(m?.latency.ttft_p95_ms)}</div></div>
        <div className="card tile"><div className="label">Tokens in / out</div>
          <div className="value">{((t?.input_tokens ?? 0) + (t?.cache_read_tokens ?? 0)).toLocaleString()}</div>
          <div className="sub">out {(t?.output_tokens ?? 0).toLocaleString()} · cache hit {t?.cache_hit_rate == null ? "–" : `${Math.round(t.cache_hit_rate * 100)}%`}</div></div>
        <div className="card tile"><div className="label">Guardrail events</div><div className="value">{t?.guardrail_events ?? 0}</div>
          <div className="sub">flags + blocks</div></div>
      </div>

      <div className="card">
        <h2>Cost per conversation</h2>
        <BarChart label="Cost per conversation, oldest to newest" format={usd} axisZero="$0"
          data={convs.map((c) => ({ label: new Date(c.start * 1000).toLocaleString(), value: c.cost_usd,
            detail: `${c.calls} calls · ${c.tokens.toLocaleString()} tokens · ${ms(c.latency_ms)}` }))} />
      </div>

      <div className="card">
        <h2>Latency per model call</h2>
        <LineChart label="Total latency and time to first token per model call" format={ms} axisZero="0"
          xLabels={calls.map((c) => new Date(c.ts * 1000).toLocaleTimeString())}
          series={[
            { name: "Total latency", color: "var(--series-1)", values: calls.map((c) => c.latency_ms) },
            { name: "Time to first token", color: "var(--series-2)", values: calls.map((c) => c.ttft_ms) },
          ]} />
      </div>

      <div className="card">
        <h2>Tools</h2>
        {m && m.tools.length === 0 ? <p className="muted">No tool calls yet.</p> : (
          <table>
            <thead><tr><th>Tool</th><th className="num">Calls</th><th className="num">Errors</th><th className="num">Blocked</th><th className="num">p50</th><th className="num">p95</th></tr></thead>
            <tbody>{m?.tools.map((x) => (
              <tr key={x.name}><td className="mono">{x.name}</td><td className="num">{x.calls}</td>
                <td className="num">{x.errors}</td><td className="num">{x.blocked}</td>
                <td className="num">{ms(x.p50_ms)}</td><td className="num">{ms(x.p95_ms)}</td></tr>))}</tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h2>Guardrail events</h2>
        {m && m.guardrails.length === 0 ? <p className="muted">None in this window.</p> : (
          <table>
            <thead><tr><th>When</th><th>Kind</th><th>Detail</th></tr></thead>
            <tbody>{m?.guardrails.map((g, i) => (
              <tr key={i}><td className="muted">{new Date(g.ts * 1000).toLocaleString()}</td>
                <td><span className={`badge ${g.kind.includes("blocked") ? "bad" : "warn"}`}>🛡 {g.kind.replace("_", " ")}</span></td>
                <td>{g.detail}</td></tr>))}</tbody>
          </table>
        )}
      </div>

      <div className="card">
        <div style={{ display: "flex", alignItems: "center" }}>
          <h2 style={{ flex: 1, margin: 0 }}>Every model call</h2>
          <button className="secondary" onClick={() => setShowTable(!showTable)}>{showTable ? "Hide" : "Show"} table</button>
        </div>
        {showTable && (
          <table style={{ marginTop: 10 }}>
            <thead><tr><th>Time</th><th>Step</th><th className="num">In</th><th className="num">Cache</th><th className="num">Out</th><th className="num">Cost</th><th className="num">Latency</th><th className="num">TTFT</th><th>Stop</th></tr></thead>
            <tbody>{[...(m?.calls ?? [])].reverse().slice(0, 200).map((c, i) => (
              <tr key={i}><td className="muted">{new Date(c.ts * 1000).toLocaleTimeString()}</td><td>{c.step}</td>
                <td className="num">{c.input_tokens}</td><td className="num">{c.cache_read_tokens}</td><td className="num">{c.output_tokens}</td>
                <td className="num">{usd(c.cost_usd)}</td><td className="num">{ms(c.latency_ms)}</td><td className="num">{ms(c.ttft_ms)}</td>
                <td className="mono">{c.stop_reason}</td></tr>))}</tbody>
          </table>
        )}
      </div>
    </div>
  );
}
