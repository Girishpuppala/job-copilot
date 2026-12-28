"""
Print raw retrieval numbers for every scoring requirement, to calibrate embedding relevance.

    uv run python -m evals.calibrate
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, rag  # noqa: E402

config.RESUME_PATH = Path("/nonexistent/resume.md")  # calibrate on the sample resume the cases are written for

CASES = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))

idx = rag.get_index()
print("mode:", idx.mode, "| chunks:", len(idx.chunks))
rows = []
for case in CASES["scoring"]:
    for req in case["requirements"]:
        q = req["text"]
        dense = idx._dense_scores(q) or []
        toks = {t for t in rag.tokenize(q) if not t[0].isdigit()} or set(rag.tokenize(q))
        wt = {t: (rag.FILLER_WEIGHT if t in rag.REQUIREMENT_FILLER else 1.0) * idx.bm25.idf.get(t, 2.5) for t in toks}
        total = sum(wt.values()) or 1.0
        kw = [sum(wt[t] for t in toks & set(c.tokens)) / total for c in idx.chunks]
        srt = sorted(dense)
        median = srt[len(srt) // 2] if srt else 0
        best = max(range(len(dense)), key=lambda i: dense[i]) if dense else 0
        top = idx.search(q, 1)[0]
        rows.append({
            "case": case["name"].split(":")[0], "req": q, "imp": req["importance"],
            "kw_best": round(max(kw), 2), "dense_best": round(dense[best], 3) if dense else None,
            "dense_2nd": round(srt[-2], 3) if len(srt) > 1 else None,
            "median": round(median, 3), "p90": round(srt[int(0.9 * (len(srt) - 1))], 3) if srt else None,
            "dense_chunk": idx.chunks[best].id if dense else None,
            "final_rel": top["relevance"], "final_chunk": top["chunk_id"],
            "want": case["expect_status"].get(q, ""),
        })

print(f"{'requirement':48} {'kw':>5} {'best':>6} {'2nd':>6} {'p90':>6} {'med':>6} {'rel':>5}  dense-chunk / want")
for r in rows:
    print(f"{r['req'][:48]:48} {r['kw_best']:5} {r['dense_best']:6} {r['dense_2nd']:6} {r['p90']:6} {r['median']:6} "
          f"{r['final_rel']:5}  {r['dense_chunk']} {('-> want ' + r['want']) if r['want'] else ''}")
out = ROOT / "evals" / "calibration.json"
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("\nSaved", out)
