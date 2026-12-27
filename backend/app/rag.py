"""
Resume RAG: split the resume into chunks, index them, and retrieve the best evidence for a query.

Retrieval is hybrid when possible:
  * BM25 keyword search (always available, pure Python)
  * dense embeddings from a small local model via fastembed (BAAI/bge-small-en-v1.5, ~70 MB, runs on CPU)
The two rankings are merged with reciprocal-rank fusion. If fastembed or the model download isn't
available, it silently falls back to BM25 only (the /api/health endpoint tells you which is active).
"""

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import config

log = logging.getLogger("copilot.rag")

DENSE_MARGIN = float(__import__("os").environ.get("COPILOT_DENSE_MARGIN", "0.04"))
DENSE_SPREAD = float(__import__("os").environ.get("COPILOT_DENSE_SPREAD", "0.14"))

_WORD = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the to was were will with "
            "you your we our this these those i me my they them their he she his her not but if into over "
            "than then so such can may per via etc using use used".split())

# Common equivalents so keyword search can match "JS" to "JavaScript" and so on.
_SYNONYMS = {
    "js": "javascript", "ts": "typescript", "py": "python", "k8s": "kubernetes", "postgres": "postgresql",
    "llms": "llm", "genai": "llm", "aws": "amazon-web-services", "gcp": "google-cloud",
    "nodejs": "node.js", "node": "node.js", "reactjs": "react",
}


def _stem(w: str) -> str:
    """A very small stemmer: mentoring/mentored/mentors -> mentor."""
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed") and not w.endswith("eed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus stop words, with synonyms mapped and hyphenated words also split into parts."""
    out = []
    for w in _WORD.findall(text.lower().replace("ci/cd", "ci-cd")):
        w = w.strip(".-")
        if not w or w in _STOP:
            continue
        w = _SYNONYMS.get(w, w)
        out.append(_stem(w))
        if "-" in w:
            out.extend(_stem(_SYNONYMS.get(p, p)) for p in w.split("-") if p and p not in _STOP)
    return out


@dataclass
class Chunk:
    id: str
    section: str
    text: str
    tokens: list[str] = field(default_factory=list)


def chunk_resume(text: str) -> list[Chunk]:
    """One chunk per bullet or paragraph, each labelled with its section and (in Experience) its job.
    Small chunks make the evidence for each requirement precise."""
    chunks, section, context, para = [], "Summary", "", []
    counter = Counter()

    def add(body: str):
        body = body.strip()
        if not body:
            return
        counter[section] += 1
        slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
        chunks.append(Chunk(f"{slug}-{counter[section]}", section, f"{context}: {body}" if context else body))

    def flush_para():
        if para:
            add(" ".join(para))
            para.clear()

    for raw in text.splitlines():
        line = raw.strip()
        heading = re.match(r"^#{1,6}\s+(.*)$", line) or re.match(r"^([A-Z][A-Z &/]{3,})\s*:?$", line)
        if heading:
            flush_para()
            section, context = heading.group(1).strip().title(), ""
            continue
        if not line:
            flush_para()
            continue
        bold = re.match(r"^\*\*(.+?)\*\*\s*(.*)$", line)
        bullet = re.match(r"^([-*•]|\d+\.)\s+(.*)$", line)
        if bold:  # "**Company — Role (dates)**" sets the context for the bullets under it
            flush_para()
            context = bold.group(1).strip()
            if bold.group(2) or section.lower() not in ("experience", "work experience"):
                add(bold.group(2) or "")
            if not bold.group(2) and section.lower() not in ("experience", "work experience"):
                chunks.append(Chunk(f"{re.sub(r'[^a-z0-9]+', '-', section.lower()).strip('-')}-{counter[section] + 1}",
                                    section, context))
                counter[section] += 1
        elif bullet:
            flush_para()
            para.append(bullet.group(2))  # continuation lines below get joined to this bullet
        else:
            para.append(line)
    flush_para()
    for c in chunks:
        c.tokens = tokenize(f"{c.section} {c.text}")
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in set(query):
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


class _Embedder:
    _instance = None
    _failed = False

    @classmethod
    def get(cls):
        if cls._instance is not None or cls._failed or config.EMBEDDINGS == "bm25":
            return cls._instance
        try:
            from fastembed import TextEmbedding
            cls._instance = TextEmbedding(config.EMBED_MODEL)
            log.info("Local embeddings ready: %s", config.EMBED_MODEL)
        except Exception as err:  # not installed, or model download blocked
            cls._failed = True
            if config.EMBEDDINGS == "fastembed":
                raise
            log.warning("Local embeddings unavailable (%s); using keyword search only.", err)
        return cls._instance


def _normalize(vectors):
    import numpy as np
    v = np.asarray(vectors, dtype="float32")
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


class ResumeIndex:
    def __init__(self, text: str, source: str = "resume"):
        self.source = source
        self.text = text
        self.chunks = chunk_resume(text)
        self.bm25 = BM25([c.tokens for c in self.chunks])
        self.vectors = None
        emb = _Embedder.get()
        if emb is not None and self.chunks:
            self.vectors = _normalize(list(emb.passage_embed([f"{c.section}: {c.text}" for c in self.chunks])))

    @property
    def mode(self) -> str:
        return "hybrid (embeddings + BM25)" if self.vectors is not None else "keyword (BM25)"

    def _dense_scores(self, query: str) -> list[float] | None:
        if self.vectors is None:
            return None
        q = _normalize(list(_Embedder.get().query_embed([query])))[0]
        return (self.vectors @ q).tolist()

    def search(self, query: str, k: int = 4) -> list[dict]:
        """Top-k chunks with a 0-1 relevance score, fused from BM25 and dense rankings."""
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        bm = self.bm25.scores(q_tokens)
        dense = self._dense_scores(query)

        # Absolute relevance (so scores mean something across queries, not just a ranking):
        #  - keyword: share of query terms found in the chunk, weighted by how rare the term is
        #  - dense: how far a chunk's similarity stands out above the median chunk for this query.
        #    Embedding models give even unrelated text similarities around 0.5-0.7, so a fixed cutoff
        #    would over-credit; comparing against the resume's own median is self-calibrating.
        q_set = set(q_tokens)
        total_idf = sum(self.bm25.idf.get(t, 2.5) for t in q_set) or 1.0
        keyword_rel = [sum(self.bm25.idf.get(t, 2.5) for t in q_set & set(c.tokens)) / total_idf for c in self.chunks]
        dense_rel = None
        if dense:
            median = sorted(dense)[len(dense) // 2]
            dense_rel = [min(1.0, max(0.0, (s - median - DENSE_MARGIN) / DENSE_SPREAD)) for s in dense]

        rankings = [sorted(range(len(bm)), key=lambda i: -bm[i])]
        if dense:
            rankings.append(sorted(range(len(dense)), key=lambda i: -dense[i]))
        rrf = Counter()
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                rrf[i] += 1 / (60 + rank)

        # Fusion picks a wide candidate pool; the final order is by relevance (fusion breaks ties).
        results = []
        for i, fused in rrf.most_common(max(k * 3, 8)):
            rel = max(keyword_rel[i], dense_rel[i]) if dense_rel else keyword_rel[i]
            c = self.chunks[i]
            results.append({"chunk_id": c.id, "section": c.section, "text": c.text,
                            "relevance": round(rel, 3), "_fused": fused})
        results.sort(key=lambda r: (-r["relevance"], -r["_fused"]))
        for r in results:
            r.pop("_fused")
        return results[:k]


# --- loading the resume -----------------------------------------------------------

def read_resume_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="replace")


_index: ResumeIndex | None = None


def get_index() -> ResumeIndex:
    global _index
    if _index is None:
        path = config.RESUME_PATH if config.RESUME_PATH.exists() else config.SAMPLE_RESUME_PATH
        _index = ResumeIndex(read_resume_file(path), source=path.name)
    return _index


def set_resume_text(text: str, source: str) -> ResumeIndex:
    global _index
    _index = ResumeIndex(text, source=source)
    return _index
