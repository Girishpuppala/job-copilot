"""A PDF resume keeps its exact layout: only rewritten lines change, and rewrites must fit."""

import asyncio
from pathlib import Path

import pymupdf
import pytest

from app import config, pdf_edit, rag, tailor
from app.tools import ToolContext, score_resume, tailor_resume

FONT = str(pdf_edit.FONT_DIR / "LiberationSerif-Regular.ttf")
BOLD = str(pdf_edit.FONT_DIR / "LiberationSerif-Bold.ttf")
LEFT, RIGHT, SIZE = 50, 562, 10

BULLET_1 = ("Built a hybrid retrieval system combining BM25 keyword search with dense embeddings to improve "
            "retrieval of financial terms and ticker symbols, raising Hit Rate@10 from 71% to 94% on an internal set.")
BULLET_2 = "Added guardrails to stop prompt injection and off-topic queries before they reach the model."
BULLET_3 = ("Engineered distributed data pipelines using PySpark and AWS EMR to transform clinical data for "
            "machine learning workflows, improving daily runtime by 42%.")


def _justify(page, text, x0, x1, y, font, fontname):
    """Lay out text like a browser does: justified lines, last line left-aligned. Returns next y."""
    words, lines, cur = text.split(), [], []
    for w in words:
        if cur and font.text_length(" ".join(cur + [w]), SIZE) > x1 - x0:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    lines.append(cur)
    for i, ln in enumerate(lines):
        widths = [font.text_length(w, SIZE) for w in ln]
        gap = font.text_length(" ", SIZE)
        if i < len(lines) - 1 and len(ln) > 1:
            gap = (x1 - x0 - sum(widths)) / (len(ln) - 1)
        x = x0
        for w, ww in zip(ln, widths):
            page.insert_text((x, y), w, fontsize=SIZE, fontname=fontname, fontfile=FONT)
            x += ww + gap
        y += 12
    return y


def make_resume_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    font = pymupdf.Font(fontfile=FONT)
    y = 60
    page.insert_text((LEFT, y), "Sam Rivera", fontsize=18, fontname="lsb", fontfile=BOLD)
    y += 26
    page.insert_text((LEFT, y), "SUMMARY", fontsize=12, fontname="lsb", fontfile=BOLD)
    page.draw_line((LEFT, y + 3), (RIGHT, y + 3))
    y += 16
    y = _justify(page, "AI engineer with 5 years building retrieval and LLM systems in finance and healthcare, "
                       "shipping production RAG with evals in CI.", LEFT, RIGHT, y, font, "ls")
    y += 6
    page.insert_text((LEFT, y), "EXPERIENCE", fontsize=12, fontname="lsb", fontfile=BOLD)
    page.draw_line((LEFT, y + 3), (RIGHT, y + 3))
    y += 16
    page.insert_text((LEFT, y), "Acme Bank, NY | Jan 2021 - Current | AI Engineer", fontsize=11, fontname="lsb", fontfile=BOLD)
    y += 14
    for b in (BULLET_1, BULLET_2, BULLET_3):
        page.insert_text((LEFT + 8, y), "\u2022", fontsize=SIZE, fontname="ls", fontfile=FONT)
        y = _justify(page, b, LEFT + 20, RIGHT, y, font, "ls")
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(LEFT, 48, 140, 62), "uri": "https://example.com"})
    doc.save(str(path))
    return path


@pytest.fixture
def pdf_resume(tmp_path, monkeypatch):
    path = make_resume_pdf(config.DATA_DIR / "resume_original.pdf")
    text = rag.read_resume_file(path)
    config.RESUME_PATH.write_text(text, encoding="utf-8")
    rag.set_resume_text(text, "resume.pdf")
    tailor._LAYOUT_CACHE.clear()
    yield path
    tailor._LAYOUT_CACHE.clear()


def test_finds_each_bullet_with_its_geometry(pdf_resume):
    layout = pdf_edit.PdfLayout(pdf_resume)
    s1 = layout.find(BULLET_1)
    assert s1 and s1.capacity == 2 and s1.justified and abs(s1.x0 - (LEFT + 20)) < 1.5
    s2 = layout.find(BULLET_2)
    assert s2 and s2.capacity == 1 and not s2.justified
    assert layout.find("A sentence that is not on the page at all") is None


def test_rewrite_replaces_only_that_bullet(pdf_resume, tmp_path):
    new = BULLET_2.replace("Added guardrails", "Built LLM guardrails")
    out = tmp_path / "out.pdf"
    report = pdf_edit.tailor_pdf(pdf_resume, [(BULLET_2, new)], out)
    assert report[0]["applied"]
    before, after = pymupdf.open(str(pdf_resume))[0], pymupdf.open(str(out))[0]
    text = " ".join(after.get_text().split())
    assert "Built LLM guardrails" in text and "Added guardrails" not in text
    assert " ".join(BULLET_1.split()) in text and " ".join(BULLET_3.split()) in text   # neighbours untouched
    assert len(after.get_links()) == len(before.get_links())
    assert len(after.get_drawings()) == len(before.get_drawings())                     # rules kept
    assert after.get_text().count("\u2022") == 3                                       # bullets kept
    # Same baseline as before for the rewritten line.
    y_before = [b for b in before.get_text("words") if b[4] == "guardrails"][0][3]
    y_after = [b for b in after.get_text("words") if b[4] == "guardrails"][0][3]
    assert abs(y_before - y_after) < 1.0


def test_rewrite_that_needs_more_lines_is_refused(pdf_resume, tmp_path):
    long = BULLET_2 + " It also logs every blocked request to a dashboard reviewed weekly by the security team."
    report = pdf_edit.tailor_pdf(pdf_resume, [(BULLET_2, long)], tmp_path / "out.pdf")
    assert not report[0]["applied"] and "too long" in report[0]["reason"]


def test_tailor_tool_writes_a_pdf_and_refuses_overflow(pdf_resume):
    ctx = ToolContext("t")
    reqs = [{"text": "Prompt-injection guardrails", "importance": "must", "keywords": ["guardrails", "prompt injection"]}]
    asyncio.run(score_resume(ctx, reqs))
    chunks = rag.get_index().chunks
    guard = next(c for c in chunks if "guardrails" in c.body)
    pipe = next(c for c in chunks if "PySpark" in c.body)
    res = asyncio.run(tailor_resume(ctx, {
        guard.id: "Added LLM guardrails to stop prompt injection and off-topic queries before they reach the model.",
        pipe.id: pipe.body + " The pipelines were reviewed every quarter and documented in the team wiki for "
                             "onboarding new data engineers across three offices.",
    }))
    assert res["file_type"] == "pdf"
    rejected = {r["chunk_id"]: r["reason"] for r in res["rejected"]}
    assert "too long for your PDF layout" in rejected[pipe.id]
    assert [a["chunk_id"] for a in res["accepted"]] == [guard.id]
    from app import db
    path = Path(db.get_resume_version(res["version_id"])["file_path"])
    doc = pymupdf.open(str(path))
    assert path.suffix == ".pdf" and len(doc) == 1
    assert "Added LLM guardrails" in " ".join(doc[0].get_text().split())


def test_chunks_report_how_much_room_a_pdf_bullet_has(pdf_resume):
    from app.tools import get_resume_chunks
    res = asyncio.run(get_resume_chunks(ToolContext("t")))
    assert "layout_note" in res
    room = [c["fits_in"] for c in res["chunks"] if c.get("fits_in")]
    assert room and all(r["lines"] >= 1 and r["approx_chars"] > 50 for r in room)


def test_markdown_resume_still_gets_a_docx(fresh_db):
    tailor._LAYOUT_CACHE.clear()
    assert tailor.pdf_layout() is None


def _subset_pdf(path: Path, fontfile: str, text: str, subset: bool = False) -> Path:
    """A one-bullet PDF with its font embedded (optionally subset without a character map, as Word does)."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((70, 100), "\u2022", fontsize=SIZE, fontname="f0", fontfile=fontfile)
    page.insert_text((82, 100), text, fontsize=SIZE, fontname="f0", fontfile=fontfile)
    page.insert_text((70, 130), "Padding line so the page has a right margin to measure against here.",
                     fontsize=SIZE, fontname="f0", fontfile=fontfile)
    if subset:
        doc.subset_fonts()
    doc.save(str(path))
    return path


SANS = str(pdf_edit.FONT_DIR / "LiberationSans-Regular.ttf")


def test_uses_the_resumes_own_font_when_it_has_every_letter(tmp_path):
    original = "Built data pipelines in Python and SQL for daily reports."
    path = _subset_pdf(tmp_path / "r.pdf", SANS, original)
    layout = pdf_edit.PdfLayout(path)
    slot = layout.find(original)
    *_, own = layout.fonts_for(slot, "Built daily data pipelines in SQL and Python for reports.")  # same letters
    assert own
    sub = pdf_edit.PdfLayout(_subset_pdf(tmp_path / "s.pdf", SANS, original, subset=True))
    regular, _, own = sub.fonts_for(sub.find(original), "Built daily data pipelines in SQL and Python for reports.")
    assert not own and regular is pdf_edit._font("sans", False)   # no usable map: look-alike, never blanks


def test_edit_drawn_in_own_font_reads_back(tmp_path):
    original = "Built data pipelines in Python and SQL for daily reports."
    path = _subset_pdf(tmp_path / "r.pdf", SANS, original)
    new = "Built daily data pipelines in SQL and Python for reports."
    report = pdf_edit.tailor_pdf(path, [(original, new)], tmp_path / "o.pdf")
    assert report[0]["applied"]
    assert new in " ".join(pymupdf.open(str(tmp_path / "o.pdf"))[0].get_text().split())


def test_unlocatable_text_is_refused_not_silently_dropped(pdf_resume):
    from app.tools import get_resume_chunks  # noqa: F401
    chunks = rag.get_index().chunks
    guard = next(c for c in chunks if "guardrails" in c.body)
    guard.body = "this wording is not on the page at all, so it cannot be found anywhere in the file."
    outcome = tailor.apply_edits(rag.get_index(), {guard.id: guard.body.replace("wording", "phrasing")}, [])
    assert not outcome.accepted and "couldn't locate" in outcome.rejected[0].reason
