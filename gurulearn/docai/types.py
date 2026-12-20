"""
Field types: how to find, clean, check and normalise each kind of value.

Each type has ``find(text) -> list[(raw, start, end)]`` and
``normalize(raw) -> value or None``. OCR mistakes that are typical for a
type (``O`` for ``0`` in an amount, ``S`` for ``5`` in a GSTIN ...) are
repaired here, and checksums (GSTIN) are verified.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Callable

# --------------------------------------------------------------------------- OCR repair

_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1",
                            "|": "1", "i": "1", "!": "1", "S": "5", "s": "5", "B": "8",
                            "Z": "2", "z": "2", "G": "6", "g": "9", "q": "9", "T": "7"})
_ALPHA_FIX = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "4": "A",
                            "7": "T"})


def fix_digits(s: str) -> str:
    """Repair letters that OCR put in place of digits, only in mostly-numeric tokens."""
    def repl(m: re.Match) -> str:
        tok = m.group()
        digits = sum(c.isdigit() for c in tok)
        if digits >= max(1, (len(tok) + 1) // 2):
            return tok.translate(_DIGIT_FIX)
        return tok
    # whole tokens only: 'April2026' must not become 'Apr112026'
    return re.sub(r"(?<![A-Za-z])[0-9OoDQIl|i!SsBZzGgqT]{2,}(?![A-Za-z])", repl, s)


# --------------------------------------------------------------------------- amounts

CURRENCY_SIGNS = {"₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "$": "USD", "usd": "USD",
                  "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP", "¥": "JPY", "aed": "AED",
                  "sgd": "SGD", "aud": "AUD", "cad": "CAD"}

_AMOUNT_RE = re.compile(
    r"(?<![\w.])(?:(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)\s*)?"
    r"-?\(?\d{1,3}(?:[,\s.]\d{2,3})*(?:[.,]\d{1,2})?\)?(?:\s*(?:/-|Cr|Dr))?(?![\w])"
    r"|(?<![\w.])(?:(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)\s*)?-?\d+(?:[.,]\d{1,2})?(?![\w.])",
    re.IGNORECASE,
)


def parse_amount(raw: Any) -> float | None:
    """'₹ 1,23,456.50' -> 123456.5 ; '1.234,56' -> 1234.56 ; '(500)' -> -500."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = fix_digits(str(raw)).strip()
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")")) or s.upper().endswith("DR")
    s = re.sub(r"(?i)(₹|rs\.?|inr|usd|eur|gbp|aed|sgd|\$|€|£|/-|cr\b|dr\b)", "", s)
    s = re.sub(r"[^\d.,\s]", "", s).strip()
    s = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", s)  # '1 234' thousands
    s = s.replace(" ", "")
    if not s or not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):  # European 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = head.replace(",", "") + ("." if len(tail) in (1, 2) else "") + tail
    elif s.count(".") > 1:
        head, _, tail = s.rpartition(".")
        s = head.replace(".", "") + ("." if len(tail) in (1, 2) else "") + tail
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def find_amounts(text: str) -> list[tuple[str, int, int]]:
    out = []
    fixed = fix_digits(text)
    for m in _AMOUNT_RE.finditer(fixed):
        raw = m.group().strip()
        if re.fullmatch(r"\d{1,2}", raw) and "." not in raw:
            continue  # bare small ints are usually quantities / indexes
        out.append((text[m.start():m.end()].strip(), m.start(), m.end()))
    return out


def detect_currency(text: str) -> str | None:
    t = text.lower()
    for sign, code in CURRENCY_SIGNS.items():
        if (sign in t) if not sign.isalpha() else re.search(rf"\b{re.escape(sign)}(?=\W|\d|$)", t):
            return code
    return None


# --------------------------------------------------------------------------- dates

_MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|"
           "july|august|september|october|november|december")
_DATE_RE = re.compile(
    rf"\b\d{{1,2}}[\s\-./,]*(?:{_MONTHS})[a-z]*[\s\-./,']*\d{{2,4}}\b"
    rf"|\b(?:{_MONTHS})[a-z]*[\s\-./]*\d{{1,2}}(?:st|nd|rd|th)?[\s,\-./]+\d{{2,4}}\b"
    r"|\b\d{4}[\-./]\d{1,2}[\-./]\d{1,2}\b"
    r"|\b\d{1,2}[\-./]\d{1,2}[\-./]\d{2,4}\b",
    re.IGNORECASE,
)


def find_dates(text: str) -> list[tuple[str, int, int]]:
    fixed = fix_digits(text)
    return [(text[m.start():m.end()], m.start(), m.end()) for m in _DATE_RE.finditer(fixed)]


def parse_date(raw: Any, dayfirst: bool = True) -> str | None:
    """Return ISO 'YYYY-MM-DD' or None."""
    if raw is None:
        return None
    if isinstance(raw, (date, datetime)):
        return raw.strftime("%Y-%m-%d")
    s = fix_digits(str(raw)).strip().strip(",.")
    if not re.search(r"\d", s):
        return None
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)                       # 'April2026'
    s = re.sub(r"(\d)(?!st|nd|rd|th)([A-Za-z]{3,})", r"\1 \2", s)     # '03April'
    try:
        from dateutil import parser as du

        yearfirst = bool(re.match(r"^\d{4}", s))
        d = du.parse(s, dayfirst=dayfirst and not yearfirst, yearfirst=yearfirst, fuzzy=True,
                     default=datetime(1900, 1, 1))
    except Exception:  # noqa: BLE001
        return None
    if d.year == 1900 or not (1950 <= d.year <= 2100):
        return None
    return d.strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- Indian IDs

_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_checksum(first14: str) -> str:
    total = 0
    for i, c in enumerate(first14):
        p = _GST_CHARS.index(c) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return _GST_CHARS[(36 - total % 36) % 36]


_GSTIN_SHAPE = "DDAAAAADDDDA" + "XZX"  # D digit, A letter, X either, Z literal Z (pos 14)


def _shape_fix(s: str, shape: str) -> str:
    out = []
    for c, kind in zip(s, shape):
        if kind == "D":
            c = "1" if c == "L" else c.translate(_DIGIT_FIX)
        elif kind == "A":
            c = c.translate(_ALPHA_FIX)
        elif kind == "Z" and c in "2z":
            c = "Z"
        out.append(c)
    return "".join(out)


def valid_gstin(s: str) -> bool:
    s = s.upper()
    if not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", s):
        return False
    return gstin_checksum(s[:14]) == s[14]


def normalize_gstin(raw: Any) -> str | None:
    s = re.sub(r"[^0-9A-Za-z|]", "", str(raw)).upper()
    if len(s) != 15:
        return None
    s = _shape_fix(s, _GSTIN_SHAPE)
    if valid_gstin(s):
        return s
    # one OCR slip in an "either" position or the check digit: repair via checksum
    if re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", s):
        fixed = s[:14] + gstin_checksum(s[:14])
        for pos, alt in ((12, {"0": "O", "O": "0", "1": "I", "I": "1"}),):
            if s[pos] in alt:
                cand = s[:pos] + alt[s[pos]] + s[pos + 1:14]
                if gstin_checksum(cand) == s[14]:
                    return cand + s[14]
        if fixed[14] in "0O" and s[14] in "0O" or fixed[14] in "1I" and s[14] in "1I":
            return fixed
    return None


def find_gstins(text: str) -> list[tuple[str, int, int]]:
    out = []
    for m in re.finditer(r"\b[0-9OoIlSZ]{2}\s?[A-Z0-9]{5}\s?[0-9OoIlSZB]{4}\s?[A-Z0-9][A-Z0-9|]\s?[Z2]\s?[A-Z0-9]\b",
                         text.upper()):
        if normalize_gstin(m.group()):
            out.append((text[m.start():m.end()], m.start(), m.end()))
    return out


def normalize_pan(raw: Any) -> str | None:
    s = re.sub(r"[^0-9A-Za-z]", "", str(raw)).upper()
    if len(s) != 10:
        return None
    s = _shape_fix(s, "AAAAADDDDA")
    return s if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", s) else None


def normalize_ifsc(raw: Any) -> str | None:
    s = re.sub(r"[^0-9A-Za-z]", "", str(raw)).upper()
    if len(s) != 11:
        return None
    s = _shape_fix(s[:4], "AAAA") + "0" + s[5:]
    return s if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", s) else None


# --------------------------------------------------------------------------- simple types

def normalize_email(raw: Any) -> str | None:
    s = str(raw).strip().replace(" ", "").strip(".,;:")
    s = re.sub(r"\(at\)|\[at\]", "@", s, flags=re.I)
    m = re.search(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+", s)
    if not m:
        return None
    e = m.group()
    # OCR glued the next label on: 'a@b.comPhone' / 'a@b.inMobile'
    e = re.sub(r"(\.[a-z]{2,6})[A-Z][A-Za-z]*$", r"\1", e)
    e = re.sub(r"(?i)(\.(?:com|in|org|net|co|io|edu|gov))(phone|mobile|mob|tel|linkedin|contact|ph)$",
               r"\1", e)
    return e.lower()


def normalize_phone(raw: Any) -> str | None:
    s = fix_digits(str(raw))
    digits = re.sub(r"\D", "", s)
    if not 7 <= len(digits) <= 15:
        return None
    plus = "+" if s.strip().startswith("+") else ""
    return plus + digits


def normalize_percent(raw: Any) -> float | None:
    m = re.search(r"-?\d+(?:[.,]\d+)?", fix_digits(str(raw)))
    return float(m.group().replace(",", ".")) if m else None


def normalize_number(raw: Any) -> float | None:
    return parse_amount(raw)


def normalize_integer(raw: Any) -> int | None:
    v = parse_amount(raw)
    return int(round(v)) if v is not None else None


def normalize_id(raw: Any) -> str | None:
    s = str(raw).strip().strip(":#-.,;")
    s = re.sub(r"^(?:no\.?|number|#|:)\s*", "", s, flags=re.I).strip()
    s = s.split()[0] if s and len(s.split()) > 1 and re.search(r"\d", s.split()[0]) else s
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) >= len(letters) - 2:
        # an upper-case code: OCR 'l'/'o' are really 'I'/'O'
        s = re.sub(r"(?<=[A-Z])l|l(?=[A-Z\-])", "I", s).replace("o", "O") if any(c.isupper() for c in s) else s
    return s or None


def normalize_text(raw: Any) -> str | None:
    s = re.sub(r"\s+", " ", str(raw)).strip(" :;,-|")
    return s or None


def normalize_name(raw: Any) -> str | None:
    s = normalize_text(raw)
    if not s:
        return None
    words = s.split()
    caps = [w for w in words if w[:1].isupper()]
    if len(caps) >= len(words) - 1 and len(words) > 1:
        # OCR reads a capital I as l: 'Ananya lyer' -> 'Ananya Iyer'
        words = ["I" + w[1:] if re.fullmatch(r"l[a-z]{2,}", w) else w for w in words]
    return " ".join(words)


def _find_pattern(pattern: str, flags: int = re.I) -> Callable[[str], list]:
    rx = re.compile(pattern, flags)
    return lambda text: [(m.group(), m.start(), m.end()) for m in rx.finditer(text)]


TYPES: dict[str, dict[str, Callable]] = {
    "amount": {"find": find_amounts, "normalize": parse_amount},
    "number": {"find": find_amounts, "normalize": normalize_number},
    "integer": {"find": _find_pattern(r"\b\d[\d,]*\b"), "normalize": normalize_integer},
    "percent": {"find": _find_pattern(r"\d+(?:[.,]\d+)?\s?%"), "normalize": normalize_percent},
    "date": {"find": find_dates, "normalize": parse_date},
    "gstin": {"find": find_gstins, "normalize": normalize_gstin},
    "pan": {"find": _find_pattern(r"\b[A-Z]{5}\s?[0-9OIlSB]{4}\s?[A-Z]\b", 0), "normalize": normalize_pan},
    "ifsc": {"find": _find_pattern(r"\b[A-Z]{4}\s?[0O]\s?[A-Z0-9]{6}\b", 0), "normalize": normalize_ifsc},
    "email": {"find": _find_pattern(r"[\w.+\-]+\s?@\s?[\w\-]+(?:\.[\w\-]+)+"), "normalize": normalize_email},
    "phone": {"find": _find_pattern(r"(?<!\w)(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,5}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{4,5}(?!\w)"),
              "normalize": normalize_phone},
    "url": {"find": _find_pattern(r"(?:https?://|www\.)\S+|\blinkedin\.com/\S+"),
            "normalize": lambda r: str(r).strip(".,;)") or None},
    "id": {"find": _find_pattern(r"\b[A-Z0-9][A-Z0-9\-/#.]{2,}\b"), "normalize": normalize_id},
    "account_number": {"find": _find_pattern(r"\b[0-9X*]{6,20}\b"),
                       "normalize": lambda r: (re.sub(r"[^\dX*]", "", fix_digits(str(r)).upper()) or None)},
    "text": {"find": lambda t: [], "normalize": normalize_text},
    "name": {"find": lambda t: [], "normalize": lambda r: normalize_name(r)},
    "address": {"find": lambda t: [], "normalize": normalize_text},
    "section": {"find": lambda t: [], "normalize": lambda r: str(r).strip() or None},
    "list": {"find": lambda t: [], "normalize": lambda r: r if isinstance(r, list) else
             [x.strip() for x in re.split(r"[,;•·|\n]", str(r)) if x.strip()] or None},
}


def normalize(type_: str, raw: Any, dayfirst: bool = True) -> Any:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if type_ == "date":
        return parse_date(raw, dayfirst=dayfirst)
    fn = TYPES.get(type_, TYPES["text"])["normalize"]
    try:
        return fn(raw)
    except Exception:  # noqa: BLE001
        return None


def find(type_: str, text: str) -> list[tuple[str, int, int]]:
    fn = TYPES.get(type_, TYPES["text"])["find"]
    try:
        return fn(text)
    except Exception:  # noqa: BLE001
        return []
