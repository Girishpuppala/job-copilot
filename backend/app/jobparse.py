"""
Job-post facts that matter before applying: visa sponsorship, clearance/citizenship, seniority, years, work mode, salary.

Two layers:
  * job_signals(): deterministic patterns over the post. Visa and clearance rules are too important to leave to a
    model's paraphrase, so these always run.
  * validate_details(): checks the model's structured record (record_job_details tool). Every visa claim must quote
    the post word for word, and a model claim that contradicts the deterministic signal is overruled.
"""

import re

_SENT = re.compile(r"(?<=[.!?;\n])\s+")

NO_SPONSOR = [
    r"\b(?:not|unable to|cannot|can't|won't|will not|does not|doesn't|do not|don't|is not able to|are not able to)\s+"
    r"(?:\w+\s+){0,3}(?:sponsor|sponsorship)",
    r"\bno\s+(?:visa\s+)?sponsorship\b",
    r"\bsponsorship\s+(?:is\s+)?not\s+(?:available|provided|offered)",
    r"\bwithout\s+(?:the\s+need\s+for\s+)?(?:current\s+or\s+future\s+|future\s+)?(?:visa\s+|employer\s+)?sponsorship",
    r"\b(?:must|need to|required to)\s+be\s+(?:legally\s+)?authorized\s+to\s+work\s+in\s+the\s+(?:u\.?s\.?|united states)"
    r"(?:\s+\w+){0,4}\s+without",
    r"\bus\s+citizens?\s+(?:or\s+(?:green\s+card|permanent\s+residents?)\s+)?only\b",
]
SPONSORS = [
    r"\b(?:will|can|able to|happy to|do|does)\s+(?:(?!require|need)\w+\s+){0,2}(?:sponsor\b|sponsor\s|provide\s+(?:visa\s+)?sponsorship|offer\s+(?:visa\s+)?sponsorship)",
    r"\b(?:visa|h-?1b)\s+sponsorship\s+(?:is\s+)?(?:available|provided|offered|possible)",
    r"\bh-?1b\s+(?:transfer|sponsorship)\s+(?:welcome|available|supported)",
    r"\bwe\s+sponsor\b",
]
BOILERPLATE = re.compile(r"^(?:about the job|about (?:us|the role)|job description|description|overview)\s*:?$", re.I)
CITIZEN = r"\b(?:must\s+be\s+a\s+)?(?:u\.?s\.?|us)\s+citizen(?:ship|s)?\b(?:\s+(?:is\s+)?required)?"
CLEARANCE = r"\b(?:security\s+clearance|secret\s+clearance|ts/sci|top\s+secret|clearance\s+required|active\s+clearance)\b"

LEVELS = [  # (level, words matched case-insensitively, roman numerals / codes matched case-sensitively)
    ("intern", r"\bintern(?:ship)?\b", None),
    ("principal", r"\bprincipal\b|\bdistinguished\b", None),
    ("staff", r"\bstaff\b", None),
    ("lead", r"\blead\b|\btech lead\b", None),
    ("manager", r"\b(?:engineering\s+)?manager\b|\bhead of\b|\bdirector\b", None),
    ("senior", r"\bsenior\b|\bsr\.?(?=\s)", r"\bIII\b|\bL5\b"),
    ("mid", r"\bmid[- ]?level\b|\bintermediate\b", r"\bII\b|\bL4\b"),
    ("junior", r"\bjunior\b|\bjr\.?(?=\s)|\bentry[- ]level\b|\bnew grad\b", r"\bL3\b"),
]
SENIORITY = ["intern", "junior", "mid", "senior", "staff", "principal", "lead", "manager", "unknown"]


def _sentence(text: str, m: re.Match) -> str:
    start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start()), text.rfind(";", 0, m.start())) + 1
    ends = [i for i in (text.find(".", m.end()), text.find("\n", m.end()), text.find(";", m.end())) if i != -1]
    end = min(ends) + 1 if ends else len(text)
    return " ".join(text[start:end].split())[:300]


def _first(patterns, text):
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m
    return None


def job_signals(text: str) -> dict:
    no = _first(NO_SPONSOR, text)
    yes = _first(SPONSORS, text)
    if no:   # a "no" anywhere wins: "we sponsor some roles, but not this one" must read as no
        visa = {"status": "no_sponsorship", "quote": _sentence(text, no)}
    elif yes:
        visa = {"status": "sponsors", "quote": _sentence(text, yes)}
    elif re.search(r"\b(?:visas?|sponsor\w*|h-?1b|work authori[sz]ation)\b", text, re.I):
        m = re.search(r"\b(?:visas?|sponsor\w*|h-?1b|work authori[sz]ation)\b", text, re.I)
        visa = {"status": "unclear", "quote": _sentence(text, m)}
    else:
        visa = {"status": "not_mentioned", "quote": None}

    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    title = next((l for l in lines[:4] if not BOILERPLATE.match(l)), "")
    seniority = "unknown"
    for level, words, codes in LEVELS:   # the title says the level outright
        if re.search(words, title, re.I) or (codes and re.search(codes, title)):
            seniority = level
            break
    if seniority == "unknown":
        # In the body only trust explicit phrasing ("Senior-level", "Level: Junior", "this is a junior role"):
        # "you'll work next to a senior engineer" describes a colleague, not the job.
        for level, words, codes in LEVELS:
            w = words.strip("\\b")
            if re.search(rf"(?:{w})[- ]level|level\s*[:\-]\s*(?:{w})|(?:{w})\s+(?:role|position)\b", text[:2000], re.I):
                seniority = level
                break
    if seniority == "unknown" and re.search(r"\b(?:up to|0\s*(?:-|–|to))\s*[12]\s*(?:years?|yrs)\b", text, re.I):
        seniority = "junior"   # "up to 2 years of experience" / "0-2 years" is an early-career role

    # "0-2 years" means a floor of 0; with several "N+ years" the overall bar is the largest
    # ("2+ years managing, 6+ years as an engineer" needs 6).
    capped = re.sub(r"\b(?:up to|no more than|at most|less than)\s*\d{1,2}\s*(?:years?|yrs)\b", " ", text, flags=re.I)
    ranged = re.sub(r"(\d{1,2})\s*(?:-|–|to)\s*\d{1,2}(\s*(?:years?|yrs)\b)", r"\1\2", capped, flags=re.I)
    years = [int(y) for y in re.findall(r"(\d{1,2})\s*\+?\s*(?:or more\s+)?(?:years?|yrs)\b", ranged, re.I) if 0 < int(y) < 30]
    mode = ("remote" if re.search(r"\bremote\b", text, re.I) else None)
    if re.search(r"\bhybrid\b", text, re.I):
        mode = "hybrid"
    if re.search(r"\b(?:on-?site|in[- ]office|in the office)\s+(?:at least\s+)?\d\s+days?\b|\b\d\s+days?\s+(?:a|per)\s+week\s+(?:in|on)", text, re.I):
        mode = "hybrid"   # "onsite at least 3 days per week" is hybrid, not onsite
    if re.search(r"\b(?:on-?site|in[- ]office|onsite)\b", text, re.I) and mode != "hybrid":
        mode = mode and "hybrid" or "onsite"
    salary = re.search(r"\$\s?\d{2,3}(?:,\d{3}|k|K)(?:\s*(?:-|–|to)\s*\$?\s?\d{2,3}(?:,\d{3}|k|K))?", text)
    return {
        "visa": visa,
        "citizenship_required": bool(re.search(CITIZEN, text, re.I)) and not re.search(r"citizens?\s+of\s+any", text, re.I),
        "clearance_required": bool(re.search(CLEARANCE, text, re.I)),
        "seniority": seniority,
        "min_years": max(years) if years else None,
        "work_mode": mode,
        "salary": salary.group(0) if salary else None,
    }


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9$%+ ]+", " ", s.lower()).split())


def validate_details(details: dict, job_text: str) -> tuple[dict, list[str]]:
    """Check the model's record against the post. Returns (clean record, notes about anything corrected)."""
    signals = job_signals(job_text)
    notes = []
    out = {k: details.get(k) for k in ("title", "company", "location", "work_mode", "salary", "min_years",
                                       "must_haves", "nice_to_haves")}
    lvl = details.get("seniority")
    out["seniority"] = lvl if lvl in SENIORITY else signals["seniority"]
    if out["seniority"] == "unknown" and signals["seniority"] != "unknown":
        out["seniority"] = signals["seniority"]

    visa = details.get("visa") or {}
    status, quote = visa.get("status"), visa.get("quote")
    if status in ("sponsors", "no_sponsorship", "unclear") and (not quote or _norm(quote) not in _norm(job_text)):
        notes.append(f"visa '{status}' was not backed by an exact quote from the post; used the pattern check instead")
        status, quote = signals["visa"]["status"], signals["visa"]["quote"]
    if signals["visa"]["status"] == "no_sponsorship" and status != "no_sponsorship":
        notes.append("the post says it does not sponsor; overruled the model")
        status, quote = "no_sponsorship", signals["visa"]["quote"]
    if status not in ("sponsors", "no_sponsorship", "unclear", "not_mentioned"):
        status, quote = signals["visa"]["status"], signals["visa"]["quote"]
    out["visa"] = {"status": status, "quote": quote}
    out["citizenship_required"] = signals["citizenship_required"] or bool(details.get("citizenship_required"))
    out["clearance_required"] = signals["clearance_required"] or bool(details.get("clearance_required"))
    if out.get("min_years") is None:
        out["min_years"] = signals["min_years"]
    for key in ("work_mode", "salary"):
        if not out.get(key):
            out[key] = signals[key]
    return out, notes
