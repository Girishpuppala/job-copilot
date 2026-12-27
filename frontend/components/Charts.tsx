"use client";

// Small dependency-free SVG charts: thin marks, recessive grid, one y-axis, hover tooltips.

import { useState } from "react";

type Tip = { x: number; y: number; lines: string[] } | null;

function niceMax(v: number) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v) ?? v;
}

function Tooltip({ tip }: { tip: Tip }) {
  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: tip.x + 12, top: tip.y - 10 }}>
      {tip.lines.map((l, i) => <div key={i} style={i === 0 ? { fontWeight: 600 } : undefined}>{l}</div>)}
    </div>
  );
}

/** Vertical bars, one series. */
export function BarChart({ data, format, height = 220, label, axisZero }: {
  data: { label: string; value: number; detail?: string }[]; format: (v: number) => string; height?: number; label: string; axisZero?: string;
}) {
  const [tip, setTip] = useState<Tip>(null);
  const W = 1000, H = height, L = 60, B = 22, T = 8;
  const max = niceMax(Math.max(0, ...data.map((d) => d.value)));
  const bw = data.length ? (W - L) / data.length : 0;
  const barW = Math.max(3, Math.min(36, bw - 4));
  const y = (v: number) => T + (H - T - B) * (1 - v / max);
  if (!data.length) return <p className="muted">No data yet.</p>;
  return (
    <div className="chart" onMouseLeave={() => setTip(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {[0, 0.5, 1].map((f) => (
          <g key={f} className="axis">
            <line className="gridline" x1={L} x2={W} y1={y(max * f)} y2={y(max * f)} />
            <text x={L - 6} y={y(max * f) + 4} textAnchor="end">{f === 0 ? (axisZero ?? format(0)) : format(max * f)}</text>
          </g>
        ))}
        {data.map((d, i) => {
          const x = L + i * bw + (bw - barW) / 2;
          const top = y(d.value);
          const h = Math.max(0, H - B - top);
          const r = Math.min(4, barW / 2, h);
          return (
            <g key={i}>
              <path fill="var(--series-1)"
                d={`M${x},${H - B} V${top + r} Q${x},${top} ${x + r},${top} H${x + barW - r} Q${x + barW},${top} ${x + barW},${top + r} V${H - B} Z`} />
              {/* hit target bigger than the bar */}
              <rect x={L + i * bw} y={T} width={bw} height={H - T - B} fill="transparent"
                onMouseMove={(e) => {
                  const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                  setTip({ x: e.clientX - box.left, y: e.clientY - box.top, lines: [d.label, format(d.value), ...(d.detail ? [d.detail] : [])] });
                }} />
            </g>
          );
        })}
        <line x1={L} x2={W} y1={H - B} y2={H - B} stroke="var(--border)" />
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

/** Lines over a shared x index (e.g. call number), up to 2 series, with a hover crosshair. */
export function LineChart({ series, xLabels, format, height = 240, label, axisZero }: {
  series: { name: string; color: string; values: (number | null)[] }[]; xLabels: string[];
  format: (v: number) => string; height?: number; label: string; axisZero?: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const [tip, setTip] = useState<Tip>(null);
  const W = 1000, H = height, L = 60, B = 22, T = 8, R = 8;
  const n = xLabels.length;
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  if (!n || !all.length) return <p className="muted">No data yet.</p>;
  const max = niceMax(Math.max(...all));
  const x = (i: number) => L + (n === 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (n - 1));
  const y = (v: number) => T + (H - T - B) * (1 - v / max);
  return (
    <div className="chart" onMouseLeave={() => { setHover(null); setTip(null); }}>
      {series.length > 1 && (
        <div className="legend">{series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - box.left) / box.width) * W;
          const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1))));
          setHover(i);
          setTip({ x: e.clientX - box.left, y: e.clientY - box.top,
            lines: [xLabels[i], ...series.map((s) => `${s.name}: ${s.values[i] == null ? "–" : format(s.values[i] as number)}`)] });
        }}>
        {[0, 0.5, 1].map((f) => (
          <g key={f} className="axis">
            <line className="gridline" x1={L} x2={W - R} y1={y(max * f)} y2={y(max * f)} />
            <text x={L - 6} y={y(max * f) + 4} textAnchor="end">{f === 0 ? (axisZero ?? format(0)) : format(max * f)}</text>
          </g>
        ))}
        {series.map((s) => {
          const pts = s.values.map((v, i) => (v == null ? null : `${x(i)},${y(v)}`)).filter(Boolean);
          return <polyline key={s.name} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" points={pts.join(" ")} />;
        })}
        {hover != null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={T} y2={H - B} stroke="var(--text-secondary)" strokeDasharray="3 3" />
            {series.map((s) => s.values[hover] != null && (
              <circle key={s.name} cx={x(hover)} cy={y(s.values[hover] as number)} r={4.5} fill={s.color} stroke="var(--surface-1)" strokeWidth={2} />
            ))}
          </g>
        )}
        <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="var(--border)" />
        <g className="axis">
          <text x={L} y={H - 6}>{xLabels[0]}</text>
          <text x={W - R} y={H - 6} textAnchor="end">{xLabels[n - 1]}</text>
        </g>
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}
