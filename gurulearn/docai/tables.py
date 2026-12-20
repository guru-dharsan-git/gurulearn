"""
Read tables (invoice line items, bank transactions) from the page layout:
find the header row, use its words as column positions, and read the rows
below it until the totals.
"""

from __future__ import annotations

import re

from . import types as T
from .document import Document, Line
from .rules import norm_token

COLUMNS = {
    "line_items": {
        "sno": ["sno", "slno", "sl", "s.no", "sr", "srno", "#", "no", "item#"],
        "description": ["description", "item", "items", "particulars", "product", "products", "service",
                        "services", "details", "itemdescription", "descriptionofgoods", "goods",
                        "name", "itemname", "productname", "article"],
        "hsn": ["hsn", "sac", "hsn/sac", "hsncode", "hsnsac"],
        "quantity": ["qty", "quantity", "units", "nos", "qnty", "pcs"],
        "unit": ["uom", "unit", "per"],
        "unit_price": ["rate", "price", "unitprice", "mrp", "unitcost", "rate/unit", "priceperunit",
                       "unitrate", "cost"],
        "discount": ["discount", "disc", "disc%"],
        "tax_rate": ["gst%", "tax%", "gstrate", "taxrate", "vat%", "gst", "tax", "igst", "cgst", "sgst"],
        "amount": ["amount", "total", "value", "linetotal", "netamount", "amt", "totalamount",
                   "taxablevalue", "subtotal"],
    },
    "transactions": {
        "date": ["date", "txndate", "transactiondate", "valuedate", "postingdate", "trandate", "valuedt",
                 "txndt", "dt"],
        "description": ["narration", "description", "particulars", "details", "remarks",
                        "transactiondetails", "transactionremarks", "transaction"],
        "reference": ["ref", "refno", "chqno", "cheque", "chq/refno", "chequeno", "reference",
                      "chq./ref.no.", "chqrefno", "instrumentno"],
        "debit": ["debit", "withdrawal", "withdrawals", "dr", "withdrawalamt", "debitamount",
                  "withdrawalamount", "debits", "paidout"],
        "credit": ["credit", "deposit", "deposits", "cr", "depositamt", "creditamount",
                   "depositamount", "credits", "paidin"],
        "balance": ["balance", "closingbalance", "runningbalance", "bal", "balanceamount"],
    },
}

NUMERIC = {"quantity", "unit_price", "discount", "amount", "debit", "credit", "balance", "tax_rate"}
_STOP = re.compile(r"(?i)\b(sub\s*-?\s*total|grand\s+total|total\s+amount|total\s+tax|amount\s+in\s+words|"
                   r"closing\s+balance|opening\s+balance|taxable\s+value|total\b|balance\s+due|"
                   r"terms|bank\s+details|authori[sz]ed|signature|declaration|thank\s+you)")


def _col_for(text: str, kind: str) -> str | None:
    key = "".join(norm_token(t) for t in text.split())
    key2 = re.sub(r"[^a-z0-9#%/]", "", text.lower())
    for col, names in COLUMNS[kind].items():
        if key in names or key2 in names:
            return col
    for col, names in COLUMNS[kind].items():
        for n in names:
            if len(n) >= 4 and (key.startswith(n) or n in key):
                return col
    return None


def _header(line: Line, kind: str) -> list[tuple[str, float, float]] | None:
    segs = line.segments()
    cols = []
    for s in segs:
        col = _col_for(s.text, kind)
        word_cols = [_col_for(w.text, kind) for w in s.words] if len(s.words) > 1 else []
        whole = "".join(norm_token(t) for t in s.text.split())
        exact = any(whole in names for names in COLUMNS[kind].values())
        if not exact and len({c for c in word_cols if c}) >= 2 and all(word_cols):
            col = None  # 'Qty Rate' printed close together: two columns
        if col is None and len(s.words) > 1:
            # words may be separated by single spaces in a tight layout
            for w in s.words:
                c = _col_for(w.text, kind)
                if c:
                    cols.append((c, w.x0, w.x1))
            continue
        if col:
            cols.append((col, s.x0, s.x1))
    names = [c[0] for c in cols]
    need = {"line_items": ({"description"}, {"amount", "unit_price", "quantity"}),
            "transactions": ({"date"}, {"debit", "credit", "balance"})}[kind]
    if len(set(names)) >= 3 and need[0] & set(names) and need[1] & set(names):
        seen, out = set(), []
        for c in cols:
            if c[0] not in seen:
                seen.add(c[0])
                out.append(c)
        return out
    return None


def _assign(line: Line, cols: list[tuple[str, float, float]]) -> dict[str, str]:
    centers = [((x0 + x1) / 2) for _, x0, x1 in cols]
    bounds = [(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)]
    cells: dict[str, list[str]] = {c[0]: [] for c in cols}
    for seg in line.segments():
        spans = [i for i in range(len(cols)) if _overlap(seg.x0, seg.x1, i, bounds, cols)]
        if len(spans) <= 1:
            # a segment inside one column stays together (multi-word descriptions)
            i = spans[0] if spans else _nearest((seg.x0 + seg.x1) / 2, centers)
            cells[cols[i][0]].append(seg.text)
        else:
            for w in seg.words:
                cells[cols[_col_index(w.cx, bounds)][0]].append(w.text)
    return {k: " ".join(v).strip() for k, v in cells.items()}


def _overlap(x0: float, x1: float, i: int, bounds: list[float], cols) -> bool:
    lo = bounds[i - 1] if i > 0 else -1e9
    hi = bounds[i] if i < len(bounds) else 1e9
    return min(x1, hi) - max(x0, lo) > 0.25 * (x1 - x0)


def _col_index(x: float, bounds: list[float]) -> int:
    for i, b in enumerate(bounds):
        if x < b:
            return i
    return len(bounds)


def _nearest(x: float, centers: list[float]) -> int:
    return min(range(len(centers)), key=lambda i: abs(centers[i] - x))


def _clean(row: dict[str, str], kind: str, dayfirst: bool) -> dict:
    out: dict = {}
    for k, v in row.items():
        if k in NUMERIC:
            if k == "tax_rate":
                out[k] = T.normalize_percent(v) if v else None
            else:
                out[k] = T.parse_amount(v) if v and re.search(r"\d", v) else None
        elif k == "date":
            out[k] = T.parse_date(v, dayfirst) if v else None
        else:
            out[k] = v or None
    return out


def extract_table(doc: Document, kind: str = "line_items", dayfirst: bool = True) -> list[dict]:
    rows: list[dict] = []
    for page in doc.pages:
        cols = None
        for ln in page.lines:
            if cols is None:
                cols = _header(ln, kind)
                continue
            text = ln.text
            if _header(ln, kind):
                continue
            if _STOP.search(text) and not (kind == "transactions" and T.find_dates(text)):
                if rows or kind == "line_items":
                    cols = None if kind == "transactions" else cols
                    if kind == "line_items":
                        break
                continue
            raw = _assign(ln, cols)
            has_number = any(raw.get(c) and re.search(r"\d", raw[c]) for c in NUMERIC if c in raw)
            if kind == "transactions":
                has_date = bool(raw.get("date") and T.find_dates(raw["date"]))
                if not has_date:
                    if rows and not has_number and raw.get("description"):
                        rows[-1]["description"] = ((rows[-1].get("description") or "") + " " +
                                                   raw["description"]).strip()
                        continue
                    if not has_number:
                        continue
                    if not rows:
                        continue
            else:
                if not has_number:
                    desc = " ".join(v for v in raw.values() if v)
                    if rows and desc and len(desc) < 120:
                        rows[-1]["description"] = ((rows[-1].get("description") or "") + " " + desc).strip()
                    continue
            row = _clean(raw, kind, dayfirst)
            row["page"] = page.number
            rows.append(row)
    if kind == "line_items":
        for r in rows:
            q, p, a = r.get("quantity"), r.get("unit_price"), r.get("amount")
            if q is not None and p is not None and a is not None:
                r["check_ok"] = bool(abs(q * p - a) <= max(1.0, 0.02 * abs(a)))
    return rows
