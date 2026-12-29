"""
Resume tailoring: rewrite existing bullets for one job, re-score, and keep the best grounded version.

The model proposes rewrites ({chunk_id: new_text}). Every rewrite must pass deterministic checks before it
is used, because a score optimizer is tempted to stuff keywords:

  * only Summary, Experience, Skills and Projects bullets can change (never your name, contact, education)
  * no skill, tool or name the job asks for that your resume doesn't already contain
  * an Experience bullet may only mention skills from the same job (no moving Kubernetes from one job to another)
  * no number that isn't in the original bullet (no inventing "40%" or "5+ years")
  * no instruction-like text, bounded length

Accepted rewrites are applied to the original text in place, re-indexed and re-scored with the same requirements,
so the before -> after numbers are measured by the same scorer, not claimed by the model.
"""

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, db, guardrails, rag

EDITABLE_SECTIONS = ("summary", "profile", "about", "objective", "experience", "work experience",
                     "professional experience", "employment", "skills", "technical skills", "projects")
EXPERIENCE_SECTIONS = ("experience", "work experience", "professional experience", "employment", "projects")

GENERIC = rag.REQUIREMENT_FILLER  # job-post words that aren't skills; rewording with them is fine

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NAME_LIKE = re.compile(r"\b(?:[A-Z][a-z0-9]*[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z0-9]*|[A-Za-z]+[0-9+#]+[A-Za-z0-9+#.]*)\b")


@dataclass
class Review:
    chunk_id: str
    before: str
    after: str
    ok: bool
    reason: str = ""


@dataclass
class TailorOutcome:
    text: str
    accepted: list[Review] = field(default_factory=list)
    rejected: list[Review] = field(default_factory=list)


def _requirement_terms(requirements: list[dict]) -> set[str]:
    terms = set()
    for r in requirements:
        terms |= set(rag.tokenize(r["text"]))
    return {t for t in terms if t not in GENERIC and len(t) > 1}


def _section_ok(chunk: rag.Chunk) -> bool:
    return chunk.editable and chunk.section.lower() in EDITABLE_SECTIONS


# Words that describe kinds of work rather than skills: a rewrite may use them in any role.
SOFT_TERMS = set(rag.tokenize(
    "pipeline pipelines test tests testing tested regression regressions workflow workflows system systems "
    "service services feature features production deploy deployed deployment scalable scale performance "
    "quality reliability monitoring end-to-end automated automation ship shipped shipping"))


def _as_written(stems: list[str], text: str) -> str:
    """Show the words as the rewrite wrote them ("infrastructure"), not their stems ("infrastructur")."""
    shown = []
    for stem in stems:
        word = next((w.strip(".,;:()") for w in text.split() if stem in rag.tokenize(w)), stem)
        if word.lower() not in (x.lower() for x in shown):
            shown.append(word)
    return ", ".join(shown)


def review_edit(chunk: rag.Chunk, new_text: str, index: rag.ResumeIndex, req_terms: set[str]) -> Review:
    new_text = " ".join(str(new_text).split()).lstrip("-*• ").strip()
    rv = Review(chunk.id, chunk.body, new_text, ok=False)
    if not _section_ok(chunk):
        rv.reason = f"'{chunk.section}' lines can't be changed (only Summary, Experience, Skills and Projects)."
        return rv
    if not new_text:
        rv.reason = "empty rewrite"
        return rv
    before_words, after_words = len(chunk.body.split()), len(new_text.split())
    if after_words > max(40, int(before_words * 1.7) + 12):
        rv.reason = f"too long ({after_words} words vs {before_words}); keep bullets tight"
        return rv
    if guardrails.detect_injection(new_text) or config.CANARY in new_text:
        rv.reason = "contains instruction-like text"
        return rv

    # Numbers: only those already in this bullet (or its job line, e.g. dates).
    allowed_numbers = set(_NUMBER.findall(chunk.body + " " + chunk.context))
    invented = [n for n in _NUMBER.findall(new_text) if n not in allowed_numbers]
    if invented:
        rv.reason = f"adds numbers not in the original bullet: {', '.join(sorted(set(invented)))}"
        return rv

    # Tools imply practices: a resume that lists Terraform supports "infrastructure as code".
    resume_tokens = rag.with_implied(rag.tokenize(index.text))
    new_tokens = set(rag.tokenize(new_text))
    skill_terms = req_terms - SOFT_TERMS   # "pipeline", "test"... describe work, they aren't skills

    # Skills the job wants that the resume never mentions: that's fabrication.
    unsupported = sorted((new_tokens & skill_terms) - resume_tokens)
    if unsupported:
        rv.reason = f"claims skills not on your resume: {_as_written(unsupported, new_text)}"
        return rv

    # Proper names / tech-looking words that appear nowhere on the resume (e.g. 'Airflow', 'GPT4').
    lowered = index.text.lower()
    candidates = set(_NAME_LIKE.findall(new_text))
    # Capitalized words mid-sentence are usually names of tools or companies ("Airflow", "Stripe").
    for m in re.finditer(r"(?<![.!?;:]\s)(?<!^)\b([A-Z][a-z][A-Za-z0-9+#.\-]*)", new_text):
        candidates.add(m.group(1).rstrip(".-"))
    new_names = sorted({w for w in candidates
                        if w.lower() not in lowered and not set(rag.tokenize(w)) <= resume_tokens})
    if new_names:
        rv.reason = f"adds names or tools not on your resume: {', '.join(new_names)}"
        return rv

    # Experience bullets: a job's bullet can only cite skills shown in that same job.
    if chunk.section.lower() in EXPERIENCE_SECTIONS and chunk.context:
        same_job = set(chunk.tokens)
        for c in index.chunks:
            if c.context == chunk.context:
                same_job |= set(c.tokens)
        same_job = rag.with_implied(same_job)
        moved = sorted((new_tokens & skill_terms) - same_job)
        if moved:
            rv.reason = (f"mentions {_as_written(moved, new_text)}, which your resume shows in a different role, "
                         f"not at {chunk.context.split(' — ')[0]}")
            return rv

    if new_text == chunk.body:
        rv.reason = "unchanged"
        return rv
    rv.ok = True
    return rv


_LAYOUT_CACHE: dict = {}


def pdf_layout():
    """The uploaded PDF's layout, when the resume came from a PDF (cached until the file changes)."""
    original = original_upload()
    if original is None or original.suffix.lower() != ".pdf":
        return None
    from . import pdf_edit
    key = (str(original), original.stat().st_mtime)
    if _LAYOUT_CACHE.get("key") != key:
        try:
            _LAYOUT_CACHE.update(key=key, layout=pdf_edit.PdfLayout(original))
        except Exception:  # unreadable PDF: fall back to a plain document
            _LAYOUT_CACHE.update(key=key, layout=None)
    return _LAYOUT_CACHE["layout"]


def layout_limits(chunk: rag.Chunk) -> dict | None:
    """How much room this bullet has in the PDF, so the model can write to fit."""
    layout = pdf_layout()
    slot = layout.find(chunk.body) if layout and chunk.body else None
    if slot is None:
        return None
    per_line = int((slot.x1 - slot.x0) / (slot.size * 0.45))   # average glyph ~0.45 em in Times/Arial
    return {"lines": slot.capacity, "approx_chars": per_line * slot.capacity}


def apply_edits(index: rag.ResumeIndex, edits: dict[str, str], requirements: list[dict]) -> TailorOutcome:
    by_id = {c.id: c for c in index.chunks}
    req_terms = _requirement_terms(requirements)
    lines = index.text.splitlines()
    outcome = TailorOutcome(text=index.text)
    replacements: dict[int, str | None] = {}

    for chunk_id, new_text in edits.items():
        chunk = by_id.get(chunk_id)
        if chunk is None:
            outcome.rejected.append(Review(chunk_id, "", str(new_text), False,
                                           "unknown chunk id; use ids from get_resume_chunks"))
            continue
        rv = review_edit(chunk, new_text, index, req_terms)
        layout = pdf_layout() if rv.ok else None
        if layout is not None:
            # Your PDF keeps its exact layout, so a rewrite must fit in the lines the original used.
            slot = layout.find(chunk.body)
            if slot is None:
                # Can't place it in the PDF (unusual layout, e.g. two columns): don't claim a change
                # the downloaded file wouldn't show.
                rv.ok = False
                rv.reason = "couldn't locate this text in your PDF's layout, so it can't be rewritten in place"
            else:
                fits, over = layout.fit(slot, rv.after)
                if not fits:
                    rv.ok = False
                    rv.reason = (f"too long for your PDF layout: this bullet has {slot.capacity} "
                                 f"line{'s' if slot.capacity > 1 else ''}; shorten by about {over + 3} characters")
        (outcome.accepted if rv.ok else outcome.rejected).append(rv)
        if rv.ok:
            first = lines[chunk.lines[0]]
            marker = re.match(r"^(\s*(?:[-*•▪●◦]|\d+\.)\s+|\s*\*\*.+?\*\*\s*)", first)
            prefix = marker.group(1) if marker else re.match(r"^\s*", first).group(0)
            replacements[chunk.lines[0]] = prefix + rv.after
            for extra in chunk.lines[1:]:
                replacements[extra] = None

    out = []
    for i, line in enumerate(lines):
        if i in replacements:
            if replacements[i] is not None:
                out.append(replacements[i])
        else:
            out.append(line)
    outcome.text = "\n".join(out) + ("\n" if index.text.endswith("\n") else "")
    return outcome


# --- output files ---------------------------------------------------------------------

TAILORED_DIR = lambda: config.DATA_DIR / "tailored"  # noqa: E731


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9 _-]+", "", s).strip().replace(" ", "_")[:40] or "job"


def write_docx(version_id: int, text: str, accepted: list[Review], label: str) -> Path:
    """Write the tailored resume as Word. If you uploaded a .docx, edit a copy of it in place so your
    formatting survives; otherwise build a clean document from the text."""
    import docx
    from docx.shared import Pt

    TAILORED_DIR().mkdir(parents=True, exist_ok=True)
    path = TAILORED_DIR() / f"resume_{version_id}_{_safe_name(label)}.docx"
    original = original_upload()

    if original is not None and original.suffix.lower() == ".docx":
        document = docx.Document(str(original))
        norm = lambda t: " ".join(t.lstrip("-*•▪●◦ ").split())  # noqa: E731
        paragraphs = list(document.paragraphs)
        for rv in accepted:
            key = norm(rv.before)[:60]
            for p in paragraphs:
                if key and norm(p.text).startswith(key):
                    runs = [r for r in p.runs if r.text]
                    if runs:
                        # Keep a leading bold label ("Languages:") in its own run so it stays bold;
                        # the rest takes the formatting of the first body run.
                        label = runs[0].text if (runs[0].bold and len(runs) > 1) else ""
                        if label and rv.after.startswith(label.strip()):
                            body_runs = runs[1:]
                            rest = rv.after[len(label.strip()):].lstrip(" ")
                            body_runs[0].text = ("" if label.endswith(" ") else " ") + rest
                        else:
                            body_runs = runs
                            body_runs[0].text = rv.after
                        for r in body_runs[1:]:
                            r.text = ""
                    break
        document.save(str(path))
        return path

    document = docx.Document()
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        h = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        bullet = re.match(r"^\s*(?:[-*•▪●◦]|\d+\.)\s+(.*)$", line)
        bold = re.match(r"^\s*\*\*(.+?)\*\*\s*(.*)$", line)
        if h:
            document.add_heading(h.group(2), level=0 if len(h.group(1)) == 1 else 1)
        elif bullet:
            document.add_paragraph(bullet.group(1).replace("**", ""), style="List Bullet")
        elif bold:
            p = document.add_paragraph()
            p.add_run(bold.group(1)).bold = True
            if bold.group(2):
                p.add_run(" " + bold.group(2))
        else:
            document.add_paragraph(line.strip().replace("**", ""))
    document.save(str(path))
    return path


def write_resume_file(version_id: int, text: str, accepted: list[Review], label: str) -> Path:
    """PDF upload -> the same PDF with only the rewritten lines changed. DOCX -> your document edited
    in place. Anything else -> a clean Word document."""
    original = original_upload()
    if original is not None and original.suffix.lower() == ".pdf" and pdf_layout() is not None:
        from . import pdf_edit
        TAILORED_DIR().mkdir(parents=True, exist_ok=True)
        path = TAILORED_DIR() / f"resume_{version_id}_{_safe_name(label)}.pdf"
        pdf_edit.PdfLayout(original).write([(rv.before, rv.after) for rv in accepted], path)
        return path
    return write_docx(version_id, text, accepted, label)


def original_upload() -> Path | None:
    for ext in (".docx", ".pdf", ".md", ".txt"):
        p = config.DATA_DIR / f"resume_original{ext}"
        if p.exists():
            return p
    return None


def save_version(job_id, application_id, base_source, text, score_before, score_after, edits, accepted, label):
    with db.tx() as c:
        cur = c.execute(
            "INSERT INTO resume_versions (created, job_id, application_id, base_source, text, score_before,"
            " score_after, edits, file_path) VALUES (?,?,?,?,?,?,?,?,?)",
            (time.time(), job_id, application_id, base_source, text, score_before, score_after,
             json.dumps(edits), ""))
        vid = cur.lastrowid
    path = write_resume_file(vid, text, accepted, label)
    with db.tx() as c:
        c.execute("UPDATE resume_versions SET file_path = ? WHERE id = ?", (str(path), vid))
    return vid, path
