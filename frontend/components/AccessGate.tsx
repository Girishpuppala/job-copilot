"use client";

// Shown only when the backend has a passcode set (a deployed copy). Local use never sees it.
import { useEffect, useState } from "react";
import { API, authHeaders, setToken } from "@/lib/api";

type State = "open" | "locked";

export default function AccessGate({ children }: { children: React.ReactNode }) {
  // Always render the page; lay the passcode form over it only when the backend asks for one.
  // (Rendering nothing while checking made Next's dev server drop the page entirely.)
  const [state, setState] = useState<State>("open");
  const [code, setCode] = useState("");
  const [error, setError] = useState<string | null>(null);

  async function probe(): Promise<boolean> {
    try {
      const res = await fetch(`${API}/api/health`, { headers: authHeaders(), cache: "no-store",
                                                     signal: AbortSignal.timeout(5000) });
      const h = await res.json();
      return !h.auth_required || h.authorized;
    } catch {
      return true; // backend down: let the page show its own "can't reach the backend" message
    }
  }

  useEffect(() => {
    probe().then((ok) => setState(ok ? "open" : "locked"));
    const lock = () => setState("locked");
    window.addEventListener("copilot-auth", lock);
    return () => window.removeEventListener("copilot-auth", lock);
  }, []);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setToken(code.trim());
    if (await probe()) { setError(null); setState("open"); }
    else { setToken(""); setError("That passcode didn't work."); }
  }

  if (state === "open") return <>{children}</>;
  return (
    <>
    <div aria-hidden="true" style={{ visibility: "hidden" }}>{children}</div>
    <div style={{ position: "fixed", inset: 0, background: "var(--bg, #111)", zIndex: 50, overflow: "auto" }}>
    <div className="card" style={{ maxWidth: 380, margin: "80px auto" }}>
      <h1 style={{ marginTop: 0 }}>Job Copilot</h1>
      <p className="muted">This copy is private. Enter the passcode to continue.</p>
      <form onSubmit={submit} style={{ display: "flex", gap: 8 }}>
        <input type="password" autoFocus value={code} onChange={(e) => setCode(e.target.value)}
               placeholder="Passcode" aria-label="Passcode" style={{ flex: 1 }} />
        <button className="btn" type="submit" disabled={!code.trim()}>Unlock</button>
      </form>
      {error && <p className="guard" role="alert">{error}</p>}
    </div>
    </div>
    </>
  );
}
