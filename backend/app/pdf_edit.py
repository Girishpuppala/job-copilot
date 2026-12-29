"""
Tailor a PDF resume in place: same page, same fonts, same layout, only the rewritten lines change.

How it works
  1. Read every text line of the PDF with its position, font, size and colour.
  2. Find each original bullet (or summary / skills line) by its words, so small extraction
     differences (spacing, ligatures, hyphens) don't matter.
  3. Measure whether the new wording fits in the same number of lines, at the same width,
     in the same font. If it doesn't, the edit is refused with "shorten by about N characters",
     so the page never reflows.
  4. Remove only those glyphs (redaction with no fill, keeping rules, bullets and links) and
     typeset the new text at the original baselines, justified if the original was.

Fonts: the PDF's own fonts are usually subsets (only the letters it used), so new words can't be
drawn with them. We draw with Liberation Serif / Sans, which have the same letter widths as
Times New Roman / Arial, the usual resume fonts (and are what Chrome uses for them on Linux).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

FONT_DIR = Path(__file__).resolve().parent / "fonts"
BULLETS = "•▪●◦‣∙·-–*"
_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> list[str]:
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u00ad", "")
    return [t.lower() for t in _TOKEN.findall(text)]


def _family(font_name: str) -> str:
    name = font_name.lower()
    sans = ("arial", "helvetica", "calibri", "sans", "verdana", "segoe", "roboto", "inter", "lato", "open")
    return "sans" if any(s in name for s in sans) else "serif"


def _bold(font_name: str, flags: int) -> bool:
    return bool(flags & 16) or "bold" in font_name.lower()


_FONTS: dict[tuple[str, bool], pymupdf.Font] = {}
_INK: dict[tuple[int, str], bool] = {}


def _inked(font: pymupdf.Font, ch: str) -> bool:
    """True if the font really draws this character. Some subsetters keep a character in the font's
    map but leave its outline empty; drawing with it would leave a blank."""
    key = (id(font), ch)
    if key not in _INK:
        ok = bool(font.has_glyph(ord(ch)))
        if ok and ch.isprintable():
            doc = pymupdf.open()
            page = doc.new_page(width=64, height=64)
            tw = pymupdf.TextWriter(page.rect)
            tw.append((8, 48), ch, font=font, fontsize=44)
            tw.write_text(page)
            pix = page.get_pixmap(dpi=36, colorspace=pymupdf.csGRAY)
            ok = min(pix.samples) < 200
        _INK[key] = ok
    return _INK[key]


def _font(family: str, bold: bool) -> pymupdf.Font:
    key = (family, bold)
    if key not in _FONTS:
        stem = "LiberationSans" if family == "sans" else "LiberationSerif"
        _FONTS[key] = pymupdf.Font(fontfile=str(FONT_DIR / f"{stem}-{'Bold' if bold else 'Regular'}.ttf"))
    return _FONTS[key]


@dataclass
class Line:
    page: int
    bbox: pymupdf.Rect
    baseline: float
    spans: list[dict]
    text: str


@dataclass
class Slot:
    """Where one bullet/paragraph sits on the page and how its text was set."""
    page: int
    lines: list[Line]
    x0: float
    x1: float
    baselines: list[float]
    size: float
    color: int
    family: str
    justified: bool
    font_name: str = ""        # the PDF's own font for this text (subset prefix removed)
    bold_font_name: str = ""
    label: str = ""            # leading bold text kept as is, e.g. "Languages & Data:"
    extra_baselines: list[float] = field(default_factory=list)

    @property
    def capacity(self) -> int:
        return len(self.baselines)


class PdfLayout:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.doc = pymupdf.open(str(path))
        self._own_fonts: dict[tuple[int, str], pymupdf.Font | None] = {}
        self.lines: list[Line] = []
        self.right_margin: dict[int, float] = {}
        for pno, page in enumerate(self.doc):
            # Words split on gaps, so justified lines drawn word by word (no space characters) still read right.
            words: dict[tuple[int, int], list[str]] = {}
            for w in page.get_text("words"):
                words.setdefault((w[5], w[6]), []).append(w[4])
            for block in page.get_text("dict", sort=True)["blocks"]:
                for line_no, ln in enumerate(block.get("lines", [])):
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = " ".join(words.get((block["number"], line_no), [])) or \
                        "".join(s["text"] for s in spans).strip()
                    if text and all(ch in BULLETS for ch in text.replace(" ", "")):
                        continue   # the bullet glyph on its own: leave it alone
                    if spans[0]["text"].strip() and spans[0]["text"].strip()[0] in "•▪●◦‣":
                        spans = spans[1:] or spans   # bullet glyph inside the line's first span
                    rect = pymupdf.Rect(spans[0]["bbox"])
                    for s in spans[1:]:
                        rect |= pymupdf.Rect(s["bbox"])
                    self.lines.append(Line(pno, rect, spans[0]["origin"][1], spans, text))
            xs = [ln.bbox.x1 for ln in self.lines if ln.page == pno]
            self.right_margin[pno] = max(xs) if xs else page.rect.width - 36
        # One flat token list, each token remembering its line, so a bullet is found by its words.
        self._tok: list[tuple[str, int]] = []
        for i, ln in enumerate(self.lines):
            self._tok += [(t, i) for t in _tokens(ln.text)]

    # -- finding --------------------------------------------------------------------------
    def find(self, original_text: str) -> Slot | None:
        want = _tokens(original_text.lstrip(BULLETS + " "))
        if len(want) < 3:
            return None
        words = [t for t, _ in self._tok]
        n = len(want)
        for start in range(len(words) - n + 1):
            if words[start] == want[0] and words[start:start + n] == want:
                idx = sorted({self._tok[k][1] for k in range(start, start + n)})
                lines = [self.lines[i] for i in idx]
                # The match must cover whole lines: no other words share them.
                first_line_tokens = _tokens(lines[0].text)
                last_line_tokens = _tokens(lines[-1].text)
                if first_line_tokens[0] != want[0] or last_line_tokens[-1] != want[-1]:
                    return None
                if len({ln.page for ln in lines}) != 1 or idx != list(range(idx[0], idx[-1] + 1)):
                    return None
                return self._slot(lines)
        return None

    def _slot(self, lines: list[Line]) -> Slot:
        body = [s for ln in lines for s in ln.spans]
        main = max(body, key=lambda s: len(s["text"]))
        size = main["size"]
        right = self.right_margin[lines[0].page]
        justified = len(lines) > 1 and all(abs(ln.bbox.x1 - right) < 2.0 for ln in lines[:-1])
        first = lines[0].spans[0]
        label, bold_name = "", ""
        if _bold(first["font"], first["flags"]) and not _bold(main["font"], main["flags"]):
            label, bold_name = first["text"].strip(), first["font"]
        return Slot(page=lines[0].page, lines=lines, x0=min(ln.bbox.x0 for ln in lines), x1=right,
                    baselines=[ln.baseline for ln in lines], size=size, color=main["color"],
                    family=_family(main["font"]), justified=justified, label=label,
                    font_name=main["font"], bold_font_name=bold_name)

    # -- fonts ----------------------------------------------------------------------------
    def _own_font(self, page_no: int, name: str) -> pymupdf.Font | None:
        """The font embedded in the PDF for this text, if it can be loaded."""
        if not name:
            return None
        key = (page_no, name)
        if key not in self._own_fonts:
            font = None
            def norm(n: str) -> str:   # "ABCDEF+Liberation Sans Regular" ~ "LiberationSans"
                n = re.sub(r"[^a-z0-9]", "", n.split("+")[-1].lower())
                return re.sub(r"(regular|roman|psmt|mt)$", "", n)
            for xref, _ext, _type, basefont, *_ in self.doc[page_no].get_fonts():
                if norm(basefont) == norm(name):
                    try:
                        _n, _e, _t, buf = self.doc.extract_font(xref)
                        if buf:
                            font = pymupdf.Font(fontbuffer=buf)
                    except Exception:
                        font = None
                    break
            self._own_fonts[key] = font
        return self._own_fonts[key]

    def fonts_for(self, slot: Slot, text: str) -> tuple[pymupdf.Font, pymupdf.Font, bool]:
        """(regular, bold, uses_original). The resume's own font is used when it has a glyph for every
        character of the new text (it's usually a subset: only the letters the original used).
        Otherwise Liberation Serif/Sans, which match Times New Roman/Arial letter widths."""
        regular = self._own_font(slot.page, slot.font_name)
        bold = self._own_font(slot.page, slot.bold_font_name) if slot.bold_font_name else regular
        chars = {c for c in text if not c.isspace()}
        def covers(f):
            return f is not None and all(_inked(f, c) for c in chars)
        if covers(regular) and (not slot.label or covers(bold)):
            return regular, bold or regular, True
        return _font(slot.family, False), _font(slot.family, True), False

    # -- fitting --------------------------------------------------------------------------
    def _wrap(self, slot: Slot, text: str) -> list[list[tuple[str, bool]]]:
        """Greedy line breaking with real glyph widths. Returns lines of (word, bold) pairs."""
        regular, bold, _ = self.fonts_for(slot, text)
        words: list[tuple[str, bool]] = []
        rest = text.strip()
        if slot.label and rest.startswith(slot.label):
            words += [(w, True) for w in slot.label.split()]
            rest = rest[len(slot.label):]
        words += [(w, False) for w in rest.split()]
        width = slot.x1 - slot.x0
        space = regular.text_length(" ", slot.size)
        out, cur, cur_w = [], [], 0.0
        for w, b in words:
            ww = (bold if b else regular).text_length(w, slot.size)
            need = ww if not cur else cur_w + space + ww
            if cur and need > width + 0.01:
                out.append(cur)
                cur, cur_w = [(w, b)], ww
            else:
                cur.append((w, b))
                cur_w = need
        if cur:
            out.append(cur)
        return out

    def fit(self, slot: Slot, text: str) -> tuple[bool, int]:
        """(fits, characters over). Characters over is a rough count for the 'shorten by' hint."""
        wrapped = self._wrap(slot, text)
        if len(wrapped) <= slot.capacity:
            return True, 0
        overflow_words = [w for line in wrapped[slot.capacity:] for w, _ in line]
        return False, sum(len(w) + 1 for w in overflow_words)

    # -- writing --------------------------------------------------------------------------
    def write(self, edits: list[tuple[str, str]], out_path: Path) -> list[dict]:
        """Apply (original_text, new_text) pairs and save. Returns one report entry per edit."""
        report, todo = [], []
        for before, after in edits:
            slot = self.find(before)
            if slot is None:
                report.append({"before": before, "applied": False, "reason": "not found in the PDF"})
                continue
            ok, over = self.fit(slot, after)
            if not ok:
                report.append({"before": before, "applied": False,
                               "reason": f"too long for the layout by about {over} characters"})
                continue
            todo.append((slot, after))
            report.append({"before": before, "applied": True, "reason": ""})

        for pno in {s.page for s, _ in todo}:
            page = self.doc[pno]
            for slot, _ in (t for t in todo if t[0].page == pno):
                for ln in slot.lines:
                    # A thin band around the glyph bodies only, so neighbouring lines are never touched.
                    r = pymupdf.Rect(slot.x0 - 0.5, ln.baseline - slot.size * 0.72,
                                     max(ln.bbox.x1, slot.x1) + 0.5, ln.baseline + slot.size * 0.18)
                    page.add_redact_annot(r, fill=False)
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                  graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            for slot, after in (t for t in todo if t[0].page == pno):
                self._draw(page, slot, after)
        self.doc.save(str(out_path), garbage=3, deflate=True)
        return report

    def _draw(self, page: pymupdf.Page, slot: Slot, text: str) -> None:
        regular, bold, _ = self.fonts_for(slot, text)
        color = tuple(((slot.color >> s) & 255) / 255 for s in (16, 8, 0))
        writer = pymupdf.TextWriter(page.rect, color=color)
        lines = self._wrap(slot, text)
        space = regular.text_length(" ", slot.size)
        for i, words in enumerate(lines):
            y = slot.baselines[i]
            widths = [(bold if b else regular).text_length(w, slot.size) for w, b in words]
            gap = space
            last = i == len(lines) - 1
            if slot.justified and not last and len(words) > 1:
                gap = (slot.x1 - slot.x0 - sum(widths)) / (len(words) - 1)
            x = slot.x0
            for (w, b), ww in zip(words, widths):
                writer.append((x, y), w, font=bold if b else regular, fontsize=slot.size)
                x += ww + gap
        writer.write_text(page)


def tailor_pdf(original: Path, edits: list[tuple[str, str]], out_path: Path) -> list[dict]:
    return PdfLayout(original).write(edits, out_path)
