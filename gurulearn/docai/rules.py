"""
Layout rules: find a field by its printed label and read the value next to
it, below it, or (for things like GSTIN, e-mail and PAN) by its pattern.

These need no model, run in milliseconds and are exact when the document
has clear labels, so they are tried first. Each answer carries a score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

from . import types as T
from .document import Document, Line
from .fields import KNOWN, Field

# --------------------------------------------------------------------------- tokens

_NO_WORDS = {"#", "no", "number", "num", "nbr", "nr", "no.", "n0", "numb"}


@lru_cache(maxsize=20000)
def norm_token(tok: str) -> str:
    t = tok.lower().strip(".,;()[]{}*'\"")
    if t in _NO_WORDS or re.fullmatch(r"n[o0]\.?", t):
        return "no"
    t = re.sub(r"[^a-z0-9#/&%]", "", t)
    letters = sum(c.isalpha() for c in t)
    if letters and letters >= len(t) - 2:  # OCR digits inside a word: 'N0' 'INV0ICE'
        t = t.replace("0", "o").replace("1", "l").replace("5", "s")
    return t


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"[^\s:]+|:", text)]


@lru_cache(maxsize=5000)
def _label_key(label: str) -> str:
    return "".join(norm_token(t) for t in re.findall(r"[^\s:]+", label))


def _all_labels() -> list[tuple[str, str]]:
    out = []
    for name, (_, labels, _, _) in KNOWN.items():
        for lab in labels:
            out.append((name, _label_key(lab)))
    return out


_ALL_LABELS = _all_labels() + [("__title__", _label_key(t)) for t in (
    "tax invoice", "tax invoice no", "invoice cum bill", "bill of supply", "retail invoice",
    "gst invoice", "proforma invoice", "sales invoice", "account statement", "statement of account",
    "total items", "total qty", "total quantity", "tax rate", "tax %", "gst %", "gst rate")]
_TITLE_WORDS = {"invoice", "taxinvoice", "receipt", "bill", "cashmemo", "resume", "curriculumvitae",
                "statement", "accountstatement", "purchaseorder", "quotation", "estimate", "biodata",
                "originalforrecipient", "duplicate", "original", "page", "proforma", "proformainvoice",
                "retailinvoice", "salesinvoice", "cashbill", "billofsupply", "invoicecumbill"}


@dataclass
class Candidate:
    value: object
    raw: str
    score: float
    page: int
    line: str
    method: str
    field: str = ""


@dataclass
class LabelHit:
    line: Line
    seg_index: int
    end_char: int
    score: float
    label_rank: int
    label_len: int


def _ratio(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(b) <= 4 or len(a) <= 3:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _find_label(seg_text: str, label: str, start_only: bool = False,
                strict_mid: bool = False) -> tuple[float, int, int] | None:
    """Best fuzzy occurrence of ``label`` in ``seg_text`` -> (score, start_char, end_char)."""
    key = _label_key(label)
    if not key:
        return None
    toks = [t for t in _tokens(seg_text) if t[0] != ":"]
    n = len(re.findall(r"[^\s:]+", label))
    best = None
    for i in range(len(toks)):
        if start_only and i > 0:
            break
        for size in (n, n - 1, n + 1):
            if size < 1 or i + size > len(toks):
                continue
            window = toks[i:i + size]
            joined = "".join(norm_token(t[0]) for t in window)
            r = _ratio(joined, key)
            # OCR glued label and value ('No:INV-1' / 'InvoiceNo.123'): check a prefix match
            end = window[-1][2]
            if r < 0.84 and size == n and len(joined) > len(key) and joined.startswith(key) \
                    and len(key) >= 4:
                r = 0.9
                # put the end right after the label text inside the glued token
                raw = seg_text[window[0][1]:]
                consumed, pos = 0, 0
                for pos, ch in enumerate(raw):
                    if norm_token(ch) or ch == "#":
                        consumed += 1
                    if consumed >= len(key):
                        break
                end = window[0][1] + pos + 1
            if i > 0 and r < 1.0:
                continue  # mid-sentence matches must be exact ('Supplies' is not 'Supplier')
            if i > 0 and (n == 1 or strict_mid) and not re.match(r"\s*[:#\-=]", seg_text[end:]):
                continue  # one-word label in the middle of text ('State Bank of India'): needs a ':'

            if r >= 0.84 and (best is None or r > best[0]):
                best = (r if i == 0 else r * 0.93, window[0][1], end)
    return best


def _shadowed(seg_text: str, start: int, end: int, own_key: str, own_field: str) -> bool:
    """True when a longer label of *another* field covers this hit ('sub total' for 'total')."""
    seg_norm = [(norm_token(t[0]), t[1], t[2]) for t in _tokens(seg_text) if t[0] != ":"]
    for name, key in _ALL_LABELS:
        if name == own_field or len(key) <= len(own_key) or own_key not in key:
            continue
        for i in range(len(seg_norm)):
            acc = ""
            for j in range(i, min(i + 6, len(seg_norm))):
                acc += seg_norm[j][0]
                if acc == key and seg_norm[i][1] <= start and seg_norm[j][2] >= end:
                    return True
                if len(acc) >= len(key):
                    break
    return False


def find_label_hits(doc: Document, f: Field, own_field_key: str) -> list[LabelHit]:
    hits = []
    for line in doc.lines:
        segs = line.segments()
        for si, seg in enumerate(segs):
            text = seg.text
            for rank, label in enumerate(f.labels):
                found = _find_label(text, label,
                                    strict_mid=f.type in ("text", "name", "address", "list"))
                if not found:
                    continue
                score, s, e = found
                if _shadowed(text, s, e, _label_key(label), own_field_key):
                    continue
                hits.append(LabelHit(seg, si, e, score, rank, len(_label_key(label))))
                break
    return hits


# --------------------------------------------------------------------------- value reading

def _value_from_text(f: Field, text: str, many_columns: bool, dayfirst: bool) -> tuple[object, str] | None:
    text = text.strip()
    text = re.sub(r"^[\s:#\-–.=|]+", "", text).strip()
    if not text:
        return None
    t = f.type
    if f.pattern:
        m = re.search(f.pattern, text, re.I)
        return (T.normalize_text(m.group()), m.group()) if m else None
    if t in ("amount", "number"):
        text = re.sub(r"@\s*\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?\s*%", " ", text)
        found = T.find(t, text)
        if not found:
            return None
        letters = re.sub(r"(?i)rs|inr|usd|eur|gbp|cr|dr|[^a-z]", "", text)
        found = [x for x in found if not re.match(r"\s*%", text[x[2]:x[2] + 2])]
        if not found:
            return None
        raw = found[-1][0] if (many_columns or not letters) else found[0][0]
        v = T.normalize(t, raw)
        return (v, raw) if v is not None else None
    if t in ("date", "gstin", "pan", "ifsc", "email", "phone", "url", "percent", "integer",
             "account_number"):
        for raw, _, _ in T.find(t, text):
            v = T.normalize(t, raw, dayfirst=dayfirst)
            if v is not None:
                return v, raw
        if t in ("account_number", "integer"):
            return None
        # glued OCR text: try the whole thing
        v = T.normalize(t, text.split("   ")[0], dayfirst=dayfirst)
        return (v, text) if v is not None and t not in ("date",) else None
    if t == "id":
        for tok in re.split(r"\s+", text):
            tok = tok.strip(":#.,;()")
            if not tok or norm_token(tok) in ("no", "date", "dated", "invoice", "bill"):
                continue
            if re.search(r"\d", tok) or (len(tok) >= 3 and tok.isupper()):
                return T.normalize_id(tok), tok
            return None
        return None
    first = text.split("   ")[0].strip()
    if t == "text" and len(first) > 40:
        first = re.split(r"(?<=[a-z0-9)])\.\s+(?=[A-Z])", first)[0]  # first sentence
    v = T.normalize(t, first)
    if v is None or _looks_like_label(first):
        return None
    return v, first


def _looks_like_label(text: str) -> bool:
    key = _label_key(text.rstrip(":"))
    if text.rstrip().endswith(":"):
        return True
    return len(key) >= 6 and any(key == k for _, k in _ALL_LABELS) and len(text.split()) <= 4


_KV_LINE = re.compile(r"^\s*[A-Za-z][A-Za-z .'/()&#\-]{1,30}\s*[:=]")


def _is_kv(text: str) -> bool:
    """'Invoice No: 12' style text: a different labelled value, not ours."""
    return bool(_KV_LINE.match(text))


def _lines_below(doc: Document, seg: Line, max_lines: int = 2) -> list[Line]:
    page = next(p for p in doc.pages if p.number == seg.page)
    lines = page.lines
    out = []
    width = seg.x1 - seg.x0
    for ln in lines[seg.index + 1: seg.index + 1 + max_lines + 2]:
        gap = ln.y0 - seg.y1
        if gap > 4 * max(w.h for w in seg.words):
            break
        for s in ln.segments():
            if s.x1 >= seg.x0 - 0.3 * width and s.x0 <= seg.x1 + 0.6 * max(width, 1):
                out.append(s)
                break
        if len(out) >= max_lines:
            break
    return out


def _context_bonus(doc: Document, f: Field, seg: Line) -> float:
    """Customer vs vendor: look at the headings above this spot."""
    name = f.name.lower()
    if not (name.startswith(("customer", "buyer", "client", "vendor", "seller", "supplier"))):
        return 1.0
    page = next(p for p in doc.pages if p.number == seg.page)
    above = " ".join(ln.text.lower() for ln in page.lines[max(0, seg.index - 6): seg.index + 1])
    cust = bool(re.search(r"bill(ed)? to|buyer|customer|consignee|ship to|sold to|recipient|client", above))
    if name.startswith(("customer", "buyer", "client")):
        return 1.0 if cust else 0.75
    return 0.75 if cust else 1.0


def find_by_label(doc: Document, f: Field, dayfirst: bool = True) -> list[Candidate]:
    key = re.sub(r"[^a-z0-9]+", "_", f.name.lower())
    canon = key if key in KNOWN else _canonical(key)
    hits = find_label_hits(doc, f, canon)
    cands: list[Candidate] = []
    from .tables import _header

    table_heads = {(ln.page, ln.index) for ln in doc.lines
                   if _header(ln, "line_items") or _header(ln, "transactions")}
    n_lines = max(len(doc.lines), 1)
    for h in hits:
        seg = h.line
        full_line = next(ln for ln in doc.pages[seg.page - 1].lines if ln.index == seg.index) \
            if seg.page - 1 < len(doc.pages) else seg
        segs = full_line.segments()
        rest_same = seg.text[h.end_char:] if h.end_char <= len(seg.text) else ""
        page_w = doc.pages[seg.page - 1].width if seg.page - 1 < len(doc.pages) else 1e9
        right = []
        for s in segs:
            if s.x0 <= seg.x1:
                continue
            if _is_kv(s.text) or _looks_like_label(s.text):
                break
            if f.type in ("text", "name", "address", "id") and s.x0 - seg.x1 > 0.25 * page_w:
                break
            right.append(s.text)
        options: list[tuple[str, float, str, bool]] = []
        if rest_same.strip(" :#-.|"):
            options.append((rest_same, 1.0, "label: same line", bool(right)))
        if right:
            joined = "   ".join(([rest_same.strip()] if rest_same.strip(" :#-.|") else []) + right)
            options.append((joined if f.type in ("amount", "number") else right[0], 0.95,
                            "label: right", len(right) > 1 or bool(rest_same.strip(" :#-.|"))))
        below = [] if (seg.page, seg.index) in table_heads else \
            [b for b in _lines_below(doc, seg, 3 if f.type == "address" else 1) if not _is_kv(b.text)]
        if below:
            text = ", ".join(b.text for b in below) if f.type == "address" else below[0].text
            options.append((text, 0.85, "label: below", False))
        for text, pos_w, method, many in options:
            got = _value_from_text(f, text, many, dayfirst)
            if got is None:
                continue
            value, raw = got
            score = h.score * pos_w * (1 - 0.015 * min(h.label_rank, 10))
            score *= 0.7 + 0.3 * min(seg.conf, 1.0)
            score *= _context_bonus(doc, f, seg)
            if f.type in ("amount",) and key in ("total", "grand_total", "amount_due", "closing_balance"):
                # final totals sit near the bottom
                score *= 0.95 + 0.05 * (seg.index / n_lines)
            if f.type in ("text", "name", "address") and len(str(value)) > 80:
                score *= 0.8
            cands.append(Candidate(value, raw.strip(), round(score, 4), seg.page, full_line.text,
                                   method, f.name))
            break
    return cands


def _canonical(key: str) -> str:
    from .fields import ALIASES

    return ALIASES.get(key, key)


# --------------------------------------------------------------------------- other strategies

def find_by_pattern(doc: Document, f: Field, dayfirst: bool = True) -> list[Candidate]:
    """Values that identify themselves (GSTIN, PAN, IFSC, e-mail, phone, URL)."""
    if f.type not in ("gstin", "pan", "ifsc", "email", "phone", "url"):
        return []
    if f.type == "url":
        want = f.name.lower()
        if "linkedin" not in want and "github" not in want and "url" not in want and "website" not in want:
            return []
    seen = {}
    for line in doc.lines:
        for raw, _, _ in T.find(f.type, line.text):
            v = T.normalize(f.type, raw, dayfirst=dayfirst)
            if v is None:
                continue
            if f.type == "url":
                wanted = [w for w in ("linkedin", "github") if w in f.name.lower()]
                if wanted and wanted[0] not in str(v).lower():
                    continue
            if f.type == "phone" and len(re.sub(r"\D", "", str(v))) < 10:
                continue
            if v not in seen:
                seen[v] = (raw, line)
    if not seen:
        return []
    base = 0.72 if len(seen) == 1 else 0.55
    out = []
    for i, (v, (raw, line)) in enumerate(seen.items()):
        score = base * (1 - 0.05 * i) * _context_bonus(doc, f, line)
        out.append(Candidate(v, raw, round(score, 4), line.page, line.text, "pattern", f.name))
    return out


_COMPANY = re.compile(r"\b(pvt|private|ltd|limited|llp|llc|inc|corp|corporation|co\.|company|gmbh|"
                      r"enterprises?|traders?|industries|solutions|technologies|services|stores?|"
                      r"mart|agency|associates|hospital|clinic|restaurant|cafe|hotel|bank)\b", re.I)


def find_header_name(doc: Document, f: Field) -> list[Candidate]:
    """Company / person name printed big at the top, without a label."""
    if not doc.pages:
        return []
    page = doc.pages[0]
    lines = page.lines
    if not lines:
        return []
    heights = sorted(w.h for w in page.words) or [1.0]
    med = heights[len(heights) // 2]
    person = f.name.lower() in ("name", "full_name", "candidate_name", "patient_name")
    out = []
    limit = max(4, int(len(lines) * 0.3))
    for ln in lines[:limit]:
        for seg in ln.segments():
            text = seg.text.strip(" :|-")
            key = _label_key(text)
            if not text or key in _TITLE_WORDS or len(text) < 3 or len(text) > 70:
                continue
            if re.search(r"\d{3,}|@|www\.|http|gstin|phone|mobile|\btel\b|email|invoice\s*(no|date)",
                         text, re.I):
                continue
            if re.match(r"^\d", text) or re.search(
                    r"(?i)\b(road|street|st\.|nagar|estate|floor|sector|lane|avenue|cross|layout|"
                    r"colony|phase|plot|block|near|opp\.?|district|pin)\b", text):
                continue  # an address line
            if sum(c.isalpha() for c in text) < 0.6 * len(text.replace(" ", "")):
                continue
            if _looks_like_label(text) or ":" in text:
                continue
            words = text.split()
            if person and not (1 < len(words) <= 4 and all(w[:1].isupper() for w in words if w.isalpha())):
                continue
            size = sum(w.h for w in seg.words) / len(seg.words) / med
            score = 0.5 + 0.12 * min(size - 1, 1.5) + (0.15 if _COMPANY.search(text) and not person else 0)
            score -= 0.03 * ln.index
            if person and ln.index <= 2 and size >= 0.99 * max(w.h for w in page.words) / med:
                score += 0.15  # the biggest text at the very top of a CV is the name
            score *= 0.7 + 0.3 * seg.conf
            score *= _context_bonus(doc, f, seg)
            out.append(Candidate(T.normalize_text(text), text, round(min(score, 0.8), 4), page.number,
                                 ln.text, "header", f.name))
    out.sort(key=lambda c: -c.score)
    return out[:3]


def find_section(doc: Document, f: Field) -> list[Candidate]:
    """A block under a heading ('Skills', 'Experience' ...) until the next heading."""
    lines = doc.lines
    heading_keys = {_label_key(lab) for name, (t, labs, _, _) in KNOWN.items()
                    if t in ("section", "list") for lab in labs}
    heading_keys |= {"projects", "achievements", "awards", "publications", "interests", "hobbies",
                     "references", "declaration", "personaldetails", "contact", "internships",
                     "activities", "extracurricularactivities", "trainings", "courses"}
    out = []
    for i, ln in enumerate(lines):
        text = ln.text.strip()
        head, _, inline = text.partition(":")
        key = _label_key(head)
        if len(head.split()) > 5:
            continue
        match = max((_ratio(key, _label_key(lab)) for lab in f.labels), default=0)
        if match < 0.86:
            continue
        body = [inline.strip()] if inline.strip() else []
        for nxt in lines[i + 1:]:
            nk = _label_key(nxt.text.split(":")[0])
            if nk in heading_keys and len(nxt.text.split()) <= 5:
                break
            body.append(nxt.text)
            if len(body) > 60:
                break
        content = "\n".join(b for b in body if b.strip())
        if not content:
            continue
        value = T.normalize(f.type, content)
        if f.type == "list" and isinstance(value, list):
            value = [re.sub(r"^[\-•*·▪●◦]\s*", "", v).strip() for v in value]
            value = [v for v in value if v and len(v) < 60]
        out.append(Candidate(value, content, round(0.8 * match, 4), ln.page, ln.text, "section", f.name))
    return out[:1]


def find_anywhere(doc: Document, f: Field, dayfirst: bool = True) -> list[Candidate]:
    """Last resort for dates / totals without a readable label."""
    out = []
    if f.type == "date" and f.name.lower() in ("date", "invoice_date", "bill_date", "receipt_date"):
        for ln in doc.lines[:max(8, len(doc.lines) // 2)]:
            for raw, _, _ in T.find_dates(ln.text):
                v = T.parse_date(raw, dayfirst)
                if v:
                    out.append(Candidate(v, raw, 0.4, ln.page, ln.text, "first date", f.name))
                    return out
    if f.type == "amount" and f.name.lower() in ("total", "grand_total", "amount", "total_amount"):
        best = None
        for ln in doc.lines:
            if re.search(r"(?i)phone|mobile|gstin|a/c|account|pin|zip", ln.text):
                continue
            for raw, _, _ in T.find_amounts(ln.text):
                v = T.parse_amount(raw)
                if v is not None and (best is None or v > best[0]) and not re.fullmatch(r"\d{4}", raw):
                    best = (v, raw, ln)
        if best:
            out.append(Candidate(best[0], best[1], 0.35, best[2].page, best[2].text, "largest amount",
                                 f.name))
    return out


def key_values(doc: Document) -> dict[str, str]:
    """Every 'Label: value' pair printed in the document (for unknown forms)."""
    out: dict[str, str] = {}
    for ln in doc.lines:
        for seg in ln.segments():
            for m in re.finditer(r"([A-Za-z][A-Za-z0-9 .'/()&#\-]{1,40}?)\s*[:=]\s*([^:]+?)(?=\s{3,}|$|"
                                 r"\s+[A-Za-z][A-Za-z .'/()]{1,30}\s*:)", seg.text):
                k, v = m.group(1).strip(), m.group(2).strip()
                if k and v and len(k.split()) <= 6 and k.lower() not in ("http", "https"):
                    key = re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_")
                    out.setdefault(key, v)
    return out


def rule_candidates(doc: Document, f: Field, dayfirst: bool = True) -> list[Candidate]:
    if f.type in ("section", "list"):
        cands = find_section(doc, f)
        if not cands and f.type == "list":
            cands = find_by_label(doc, f, dayfirst)
        return cands
    cands = find_by_label(doc, f, dayfirst)
    cands += find_by_pattern(doc, f, dayfirst)
    if f.position == "top" or (f.type == "name" and f.name.lower() in ("name", "full_name")):
        if not cands or max(c.score for c in cands) < 0.75:
            cands += find_header_name(doc, f)
    if not cands and f.pattern:
        for ln in doc.lines:
            m = re.search(f.pattern, ln.text, re.I)
            if m:
                cands.append(Candidate(T.normalize_text(m.group()), m.group(), 0.6, ln.page, ln.text,
                                       "pattern", f.name))
                break
    if not cands:
        cands = find_anywhere(doc, f, dayfirst)
    # merge identical values: agreement between strategies raises the score
    merged: dict[str, Candidate] = {}
    for c in sorted(cands, key=lambda c: -c.score):
        k = str(c.value).lower()
        if k in merged:
            m = merged[k]
            m.score = round(min(0.99, m.score + 0.25 * c.score * (1 - m.score)), 4)
        else:
            merged[k] = c
    return sorted(merged.values(), key=lambda c: -c.score)
