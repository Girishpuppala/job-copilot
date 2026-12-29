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

FILLER_WEIGHT = 0.3
DENSE_MARGIN = float(__import__("os").environ.get("COPILOT_DENSE_MARGIN", "0.04"))
DENSE_SPREAD = float(__import__("os").environ.get("COPILOT_DENSE_SPREAD", "0.14"))

_WORD = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the to was were will with "
            "you your we our this these those i me my they them their he she his her not but if into over "
            "than then so such can may per via etc using use used".split())

# Common equivalents so keyword search can match "JS" to "JavaScript" and so on.
_SYNONYMS = {
    "js": "javascript", "ts": "typescript", "py": "python", "k8s": "kubernetes", "postgres": "postgresql",
    "genai": "llm", "aws": "amazon-web-services", "gcp": "google-cloud",
    "nodejs": "node.js", "node": "node.js", "reactjs": "react",
    # plurals the stemmer leaves alone, and irregular verbs ("built" should match "building")
    "apis": "api", "sdks": "sdk", "llms": "llm", "dbs": "db",
    "built": "build", "led": "lead", "wrote": "write", "ran": "run", "taught": "teach", "made": "make",
    "drove": "drive", "grew": "grow", "won": "win", "began": "begin", "shipped": "ship",
}


# Words a job post uses that are not skills: rewording a bullet to use them is fine.
REQUIREMENT_FILLER = set("""
year years experience experienced professional strong solid deep expert expertise proven track record ability
able skill skilled hands hands-on knowledge familiar familiarity understanding proficient proficiency excellent
good great building build built develop developing development developed design designing designed own owning
ownership ship shipping shipped deliver delivering delivered production product products system systems service
services application applications app apps platform platforms feature features work working worked team teams
cross functional cross-functional across collaborate collaboration collaborating partner partnering lead leading led
leadership mentor mentoring mentored manage managing management senior junior staff principal engineer engineers
engineering software developer developers code coding implement implementing implementation maintain maintaining
scale scalable scaling reliable reliability robust high quality performance performant efficient modern end end-to-end
complex large small multiple various new existing internal external customer customers user users stakeholder
stakeholders business problem problems solution solutions support supporting improve improving improved
communication written verbal environment fast-paced fast paced startup company role responsibilities bachelor
master degree equivalent field related plus nice preferred required requirement requirements least minimum etc
practices best practice process processes tool tooling tools technology technologies stack framework frameworks
writing write operate operating run running real-world world day-to-day background programming program
language languages concept concepts fundamental fundamentals principle principles library libraries technique
techniques method methods approach approaches capability capabilities area areas domain domains exposure
proficiency fluency fluent depth understand demonstrated demonstrate hands-on familiarity comfortable passion
passionate interest interested motivated self-starter independently independent detail-oriented attention
excellent outstanding solid effective effectively ideal ideally similar such like including include e.g eg i.e ie
use using used utilize utilizing leverage leveraging apply applying applied relevant related equivalent
""".split())
REQUIREMENT_FILLER |= {""}  # placeholder; stemmed copies are added after _stem is defined


def _stem(w: str) -> str:
    """A very small stemmer: mentoring/mentored/mentors -> mentor; cite/cites/cited/citing -> cit."""
    s = _stem_suffix(w)
    if s != w:
        s = _stem_suffix(s)  # "embeddings" -> "embedding" -> "embedd"
    if len(s) > 3 and s.endswith("e") and not s.endswith("ee"):
        s = s[:-1]
    if len(s) > 3 and s[-1] == s[-2] and s[-1] not in "aeiouls":  # shipped -> shipp -> ship
        s = s[:-1]
    return s


def _stem_suffix(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed") and not w.endswith("eed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


REQUIREMENT_FILLER |= {_stem_suffix(w) for w in list(REQUIREMENT_FILLER)}
REQUIREMENT_FILLER |= {_stem(w) for w in list(REQUIREMENT_FILLER)}
REQUIREMENT_FILLER.discard("")


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus stop words, with synonyms mapped and hyphenated words also split into parts."""
    out = []
    for w in _WORD.findall(text.lower().replace("ci/cd", "ci-cd")):
        w = w.strip(".-")
        if not w or w in _STOP:
            continue
        mapped = _SYNONYMS.get(w)
        out.append(_stem(mapped or w))
        # Split hyphenated words the text actually contains ("retrieval-augmented"), but never a synonym's
        # expansion: "aws" -> "amazon-web-services" must not turn AWS into evidence of "web" experience.
        if "-" in w and mapped is None:
            out.extend(_stem(_SYNONYMS.get(p, p)) for p in w.split("-") if p and p not in _STOP)
    return out


# Skills that imply other skills: a bullet about "RAG" is evidence of "retrieval". Applied to resume chunks
# only (never to requirements), so they can't make a requirement easier than the resume supports.
IMPLIES = {
    "rag": ["retrieval", "generation", "llm"], "bm25": ["retrieval", "search"], "pgvector": ["vector", "retrieval"],
    "qdrant": ["vector", "retrieval"], "embedding": ["vector"], "llm-as-judg": ["eval", "judg"], "ragas": ["eval"],
    "langfuse": ["observability", "tracing", "monitoring"], "phoenix": ["observability", "tracing"],
    "cloudwatch": ["monitoring", "aws"], "sagemaker": ["aws", "ml"], "emr": ["aws"], "eks": ["kubernetes", "aws"],
    "gitlab": ["ci", "git"], "github": ["git"], "bitbucket": ["git"], "github-action": ["ci", "ci-cd", "git"], "ci-cd": ["ci"], "pyspark": ["spark", "python"],
    "fastapi": ["python", "api"], "django": ["python"], "pandas": ["python"], "xgboost": ["ml"],
    "scikit-learn": ["ml"], "pytorch": ["ml", "deep"], "tensorflow": ["ml", "deep"], "claude": ["llm"],
    "openai": ["llm"], "llamaindex": ["llm", "rag"], "next.j": ["react"], "postgresql": ["sql"], "mysql": ["sql"],
    # Tools that are, by definition, an instance of a broader practice a job post may name instead.
    "terraform": ["infrastructure", "iac"], "cloudformation": ["infrastructure", "iac", "aws"],
    "pulumi": ["infrastructure", "iac"], "kubernetes": ["container", "orchestration"], "docker": ["container"],
    "pytest": ["test"], "jest": ["test"],
}


@dataclass
class Chunk:
    id: str
    section: str
    text: str                                       # "Context: body", what search sees
    body: str = ""                                  # the bullet/paragraph itself (what tailoring may rewrite)
    context: str = ""                               # the job line above it, e.g. "Acme — Engineer (2020–2022)"
    lines: list[int] = field(default_factory=list)  # line numbers in the source text, for rewriting in place
    tokens: list[str] = field(default_factory=list)

    @property
    def editable(self) -> bool:
        return bool(self.body)


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE_RANGE = re.compile(
    rf"(?:{_MONTH}\s+|\d{{1,2}}/)?((?:19|20)\d{{2}})\s*(?:–|—|-|to)\s*(?:(?:{_MONTH}\s+|\d{{1,2}}/)?((?:19|20)\d{{2}})|(present|current|now|today))",
    re.IGNORECASE)
_SKILL_LABEL = re.compile(r"^[A-Z][\w &/+().,-]{1,40}:\s+\S")


def _ends_sentence(line: str) -> bool:
    return bool(re.search(r"[.!?]['\")\]]*$", line.strip()))


def chunk_resume(text: str) -> list[Chunk]:
    """One chunk per bullet or paragraph, each labelled with its section and (in Experience) its job.
    Small chunks make the evidence for each requirement precise."""
    chunks, section, context = [], "Header", ""  # text before the first heading: name and contact lines
    para: list[tuple[int, str]] = []
    counter = Counter()

    def slug() -> str:
        return re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")

    def add(body: str, lines: list[int]):
        body = body.strip()
        if not body:
            return
        counter[section] += 1
        chunks.append(Chunk(f"{slug()}-{counter[section]}", section, f"{context}: {body}" if context else body,
                            body=body, context=context, lines=lines))

    def flush_para():
        if para:
            add(" ".join(t for _, t in para), [i for i, _ in para])
            para.clear()

    experience = lambda: section.lower() in ("experience", "work experience", "professional experience", "employment")
    all_lines = text.splitlines()

    def next_nonblank(i: int) -> str:
        for nxt in all_lines[i + 1:]:
            if nxt.strip():
                return nxt.strip()
        return ""

    for i, raw in enumerate(all_lines):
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
        bullet = re.match(r"^([-*•▪●◦]|\d+\.)\s+(.*)$", line)
        if bold:  # "**Company — Role (dates)**" sets the context for the bullets under it
            flush_para()
            context = bold.group(1).strip()
            if bold.group(2):
                add(bold.group(2), [i])
            elif not experience():  # e.g. an Education line: searchable, but not rewritable
                counter[section] += 1
                chunks.append(Chunk(f"{slug()}-{counter[section]}", section, context, lines=[i]))
        elif bullet:
            flush_para()
            para.append((i, bullet.group(2)))  # continuation lines below get joined to this bullet
        elif DATE_RANGE.search(line) and len(line.split()) <= 25 and not _ends_sentence(line):
            # "J.P. Morgan Chase, OH | Mar 2025 – Current | AI/ML Engineer": a job header (plain-text resumes)
            flush_para()
            context = line.replace("**", "").strip()
        else:
            starts_new = (not para) or (
                (_ends_sentence(para[-1][1]) and (line[:1].isupper() or line[:1].isdigit()))
                or (_SKILL_LABEL.match(line) and not re.search(r"[,&+/]$", para[-1][1].strip())))
            nxt = next_nonblank(i)
            is_title = (section.lower() == "projects" and (not para or _ends_sentence(para[-1][1]))
                        and not re.search(r"[.!?,;:]$", line) and nxt[:1].isupper() and len(line.split()) <= 30)
            if is_title:  # "DocuMind: Cited Q&A over ... (live demo)": a project header
                flush_para()
                context = line
                continue
            if para and starts_new:
                flush_para()
            para.append((i, line))
    flush_para()
    for c in chunks:
        toks = tokenize(f"{c.section} {c.text}")
        implied = [t for tok in toks for imp in IMPLIES.get(tok, []) for t in tokenize(imp)]
        c.tokens = toks + implied
    return chunks


# Implication keys are written plainly above; store them in the tokenizer's stemmed form.
IMPLIES = {tokenize(k)[0]: v for k, v in IMPLIES.items() if tokenize(k)}


def with_implied(tokens) -> set[str]:
    """Tokens plus what they imply (terraform -> infrastructure/iac, github-action -> ci...)."""
    out = set(tokens)
    for t in list(out):
        for v in IMPLIES.get(t, []):
            out.update(tokenize(v))
    return out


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


def keyword_coverage(keywords: list, chunk_tokens: list[str]) -> float:
    """Share of keyword groups a chunk satisfies. A group is "a|b|c" (any one is enough); a multi-word
    alternative ("hugging face") needs all its words. An alternative may carry a credit, "cite~0.5", used for
    synonyms the job post itself doesn't name. Groups made only of filler words count 0.3."""
    toks = set(chunk_tokens)
    got = total = 0.0
    for group in keywords:
        alts = []
        for a in str(group).split("|"):
            a, _, credit = a.strip().partition("~")
            t = tokenize(a)
            if t:
                alts.append((t, float(credit) if credit else 1.0))
        if not alts:
            continue
        w = FILLER_WEIGHT if all(t in REQUIREMENT_FILLER for a, _ in alts for t in a) else 1.0
        total += w
        got += w * max((c for a, c in alts if set(a) <= toks), default=0.0)
    return got / total if total else 0.0


def resume_years(text: str) -> tuple[float, str]:
    """Years of work experience from date ranges in job headers (overlaps merged), or the years stated
    in the summary ("7 years of experience"), whichever is larger. Education dates are ignored."""
    import datetime as _dt
    now = _dt.date.today()
    spans = []
    section = ""
    for line in text.splitlines():
        h = re.match(r"^#{1,6}\s+(.*)$", line.strip()) or re.match(r"^([A-Z][A-Z &/]{3,})\s*:?$", line.strip())
        if h:
            section = h.group(1).lower()
            continue
        if any(w in section for w in ("education", "certification", "project")):
            continue
        for m in DATE_RANGE.finditer(line):
            start = int(m.group(1))
            end = now.year + now.month / 12 if m.group(3) else float(int(m.group(2)))  # "2017 - 2019" ~ 2 years
            start_month = re.match(_MONTH, m.group(0), re.I)
            months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
            if start_month:
                start += months.index(start_month.group(0)[:3].lower()) / 12
            end_month = re.search(rf"(?:–|—|-|to)\s*({_MONTH})", m.group(0), re.I)
            if end_month and not m.group(3):
                end = int(m.group(2)) + (months.index(end_month.group(1)[:3].lower()) + 1) / 12
            if end > start:
                spans.append((start, end))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    computed = sum(b - a for a, b in merged)
    stated = max([int(x) for x in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)\b", text[:1500], re.I)] or [0])
    if stated > computed:
        return float(stated), f"{stated}+ years stated on your resume"
    return round(computed, 1), f"about {computed:.1f} years from your job dates"


def combine_relevance(keyword: float, dense: float | None) -> float:
    """Embeddings support keyword evidence; they can't replace it.

    Calibrated on bge-small-en-v1.5 (evals/calibration.json): on short skill names the model rates
    unrelated text almost as high as real matches ("Rust" vs a "Languages: Python, Go" line scored
    0.62; "Core Web Vitals" vs an unrelated bullet 0.71, above real matches). Keyword overlap
    separates them cleanly, so a semantic match can lift partial keyword evidence to covered,
    but semantic-only evidence (no shared terms) is capped at half credit, below "partial".
    """
    if dense is None:
        return keyword
    return max(keyword, 0.5 * keyword + 0.5 * dense)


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

    def search(self, query: str, k: int = 4, keywords: list[str] | None = None) -> list[dict]:
        """Top-k chunks with a 0-1 relevance score, fused from BM25 and dense rankings.
        keywords: optional skill groups, e.g. ["python", "aws|gcp|azure"] (see keyword_coverage)."""
        if not self.chunks:
            return []
        q_tokens = tokenize(query + " " + " ".join(k.replace("|", " ") for k in keywords or []))
        bm = self.bm25.scores(q_tokens)
        dense = self._dense_scores(query)

        # Absolute relevance (so scores mean something across queries, not just a ranking):
        #  - keyword: share of query terms found in the chunk, weighted by how rare the term is
        #  - dense: how far a chunk's similarity stands out above the median chunk for this query.
        #    Embedding models give even unrelated text similarities around 0.5-0.7, so a fixed cutoff
        #    would over-credit; comparing against the resume's own median is self-calibrating.
        # Filler words in a requirement ("strong", "years", "production") are weak evidence: weight them 0.3 so
        # they can't dominate, without dropping them (dropping can shrink a requirement to one word).
        # Numbers ("5+", "8+") are never keyword evidence.
        # Coverage uses equal weights, not IDF: a skill that appears all over your resume ("Python") must count
        # as fully as a rare one. IDF is still used above for ranking.
        if keywords:
            keyword_rel = [keyword_coverage(keywords, c.tokens) for c in self.chunks]
        else:
            q_set = {t for t in q_tokens if not t[0].isdigit()} or set(q_tokens)
            weight = {t: (FILLER_WEIGHT if t in REQUIREMENT_FILLER else 1.0) for t in q_set}
            total = sum(weight.values()) or 1.0
            keyword_rel = [sum(weight[t] for t in q_set & set(c.tokens)) / total for c in self.chunks]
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
        for i, fused in rrf.most_common():
            rel = combine_relevance(keyword_rel[i], dense_rel[i] if dense_rel else None)
            c = self.chunks[i]
            results.append({"chunk_id": c.id, "section": c.section, "text": c.text,
                            "relevance": round(rel, 3), "_fused": fused})
        results.sort(key=lambda r: (-r["relevance"], -r["_fused"]))
        for r in results:
            r.pop("_fused")
        return results[:k]


# --- loading the resume -----------------------------------------------------------

def _docx_to_text(path: Path) -> str:
    """Word resumes have no '-' or '**' markers, so rebuild them from styles: headings, bullets, bold job lines."""
    import docx
    out = []
    for p in docx.Document(str(path)).paragraphs:
        t = p.text.strip()
        if not t:
            out.append("")
            continue
        style = (p.style.name if p.style is not None else "").lower()
        runs = [r for r in p.runs if r.text.strip()]
        all_bold = bool(runs) and all(r.bold or (r.style is not None and "strong" in r.style.name.lower()) for r in runs)
        if style.startswith(("heading", "title")) or (t.isupper() and len(t) < 40):
            out += ["", f"## {t.title() if t.isupper() else t}"]
        elif "list" in style or t[:1] in "-*•▪●◦" or p._p.pPr is not None and p._p.pPr.numPr is not None:
            out.append(f"- {t.lstrip('-*•▪●◦ ').strip()}")
        elif all_bold and len(t) < 160:
            out += ["", f"**{t}**"]
        else:
            out += [t, ""]
    return "\n".join(out)


def read_resume_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        return _docx_to_text(path)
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
