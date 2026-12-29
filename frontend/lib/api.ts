// Talks to the FastAPI backend. The chat endpoint streams Server-Sent Events.

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// Passcode for a deployed backend (COPILOT_ACCESS_TOKEN). Kept in this browser only.
const TOKEN_KEY = "copilot-passcode";
export function getToken(): string {
  try { return localStorage.getItem(TOKEN_KEY) ?? ""; } catch { return ""; }
}
export function setToken(t: string) {
  try { if (t) localStorage.setItem(TOKEN_KEY, t); else localStorage.removeItem(TOKEN_KEY); } catch { /* private mode */ }
}
export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const t = getToken();
  return t ? { ...extra, Authorization: `Bearer ${t}` } : extra;
}
export class AuthError extends Error {}

async function check(res: Response, what: string): Promise<Response> {
  if (res.status === 401) {
    if (typeof window !== "undefined") window.dispatchEvent(new Event("copilot-auth"));
    throw new AuthError("Passcode required");
  }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail ?? ""; } catch { /* not JSON */ }
    throw new Error(detail || `${what}: ${res.status}`);
  }
  return res;
}

/** Download a file from the backend with the passcode attached (a plain link can't send headers). */
export async function downloadFile(path: string, fallbackName: string) {
  const res = await check(await fetch(`${API}${path}`, { headers: authHeaders() }), path);
  const disp = res.headers.get("content-disposition") ?? "";
  const name = /filename="?([^";]+)"?/.exec(disp)?.[1] ?? fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function uploadResume(file: File) {
  const form = new FormData();
  form.append("file", file);
  const res = await check(await fetch(`${API}/api/resume`, { method: "POST", body: form, headers: authHeaders() }), "upload");
  return res.json();
}

export type AgentEvent =
  | { type: "conversation"; conversation_id: string }
  | { type: "step"; step: number }
  | { type: "text"; delta: string }
  | { type: "tool_start"; id: string; name: string }
  | { type: "tool_result"; id: string; name: string; input: Record<string, unknown>; ok: boolean; blocked: boolean; rejected?: boolean; result: unknown; latency_ms: number }
  | { type: "approval_request"; id: string; name: string; input: Record<string, unknown>; summary: string }
  | { type: "awaiting_approval"; conversation_id: string; ids: string[]; totals: Totals }
  | { type: "guardrail"; kind: string; message: string }
  | { type: "usage"; step: number; model: string; input_tokens: number; output_tokens: number; cache_read_input_tokens: number; cost_usd: number; latency_ms: number; ttft_ms: number | null }
  | { type: "done"; text: string; conversation_id: string; totals: Totals }
  | { type: "error"; message: string };

export type Totals = {
  steps: number; tool_calls: number; input_tokens: number; output_tokens: number;
  cost_usd: number; latency_ms: number; blocked: number;
};

export async function streamChat(
  message: string | null,
  conversationId: string | null,
  onEvent: (e: AgentEvent) => void,
  signal?: AbortSignal,
  approvals?: Record<string, "approve" | "reject">,
  model?: string,
): Promise<void> {
  const res = await fetch(`${API}/api/chat`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ message, conversation_id: conversationId, approvals, model: model || undefined }),
    signal,
  });
  await check(res, "Backend");
  if (!res.body) throw new Error("Backend returned no stream");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // SSE messages are separated by a blank line; each has one "data: {...}" line here.
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const chunk = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (line) onEvent(JSON.parse(line.slice(5)) as AgentEvent);
    }
  }
}

export async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API}${path}`, { cache: "no-store", headers: authHeaders() });
  await check(res, path);
  return res.json();
}

export async function sendJSON<T>(path: string, method: "POST" | "PATCH", body: unknown): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    method, headers: authHeaders({ "Content-Type": "application/json" }), body: JSON.stringify(body),
  });
  await check(res, path);
  return res.json();
}

export const usd = (n: number | null | undefined) =>
  n == null ? "–" : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(3)}`;
export const ms = (n: number | null | undefined) =>
  n == null ? "–" : n >= 1000 ? `${(n / 1000).toFixed(1)} s` : `${Math.round(n)} ms`;
