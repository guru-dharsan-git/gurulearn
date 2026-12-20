"""
The document intelligence agent.

For every document it:

1. reads it (text layer, or OCR for scans and photos);
2. works out what kind of document it is (invoice, receipt, resume ...);
3. reads each field with layout rules (labels, positions, patterns);
4. asks a small local LLM for every field, in one call;
5. checks every answer: is it really printed in the document, is it a valid
   date / amount / GSTIN, do subtotal + tax = total, do the transactions add
   up to the closing balance;
6. retries what failed: OCR again with stronger clean-up, then asks the LLM
   again about just those fields, telling it what was wrong;
7. returns values with a confidence and a review flag for each field.
"""

from __future__ import annotations

import re
import time
import warnings
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from . import types as T
from .document import (SUPPORTED_EXTENSIONS, Document, OCREngine, document_from_text,
                       read_document)
from .fields import TEMPLATES, Field, detect_template, make_field, template_fields
from .llm import LLM, get_llm, parse_json
from .result import ExtractionResult, ExtractionResults, FieldResult
from .rules import Candidate, key_values, rule_candidates
from .tables import extract_table

SYSTEM_PROMPT = (
    "You read business documents (invoices, receipts, statements, forms, resumes) and copy "
    "requested values exactly as they are printed. Reply with JSON only. If a value is not in "
    "the document, use null. Never invent or calculate a value that is not printed. "
    "The text may come from OCR and contain small mistakes; copy what is there."
)


class DocumentAgent:
    """Extract any field from any document, accurately and locally.

    Args:
        llm: "auto" (use Ollama if it is running, else rules only), "ollama",
            "lmstudio", "llamacpp", "openai" (any OpenAI-compatible URL via
            ``base_url=``), False for rules only, or a function ``prompt -> str``.
        model: LLM name. "auto" picks the best installed one (default
            ``qwen3:4b-instruct-2507-q4_K_M``, Apache 2.0, runs on a CPU).
        ocr: "auto", "rapidocr", "tesseract", a callable, or False.
        lang: OCR language for Tesseract ("en", "hi", "ta" ...).
        dayfirst: read 03/04/2024 as 3 April (True, default; India/UK/EU) or
            March 4 (False, US).
        min_confidence: fields below this are flagged for review.
        retries: how many self-correction rounds to run on weak fields.
        tables: also read line items / transactions.
        verbose: print progress.
    """

    def __init__(self, llm: Any = "auto", model: str = "auto", ocr: Any = "auto", lang: str = "en",
                 dayfirst: bool = True, min_confidence: float = 0.7, retries: int = 1,
                 tables: bool = True, dpi: int = 300, max_chars: int = 12000, verbose: bool = False,
                 **llm_kwargs: Any):
        self.ocr = ocr
        self.lang = lang
        self.dayfirst = dayfirst
        self.min_confidence = min_confidence
        self.retries = retries
        self.tables = tables
        self.dpi = dpi
        self.max_chars = max_chars
        self.verbose = verbose
        self._llm_spec = (llm, model, llm_kwargs)
        self._llm: LLM | None | str = "unset"
        self._ocr_engine: OCREngine | None = None

    # ------------------------------------------------------------------ setup
    @property
    def llm(self) -> LLM | None:
        if self._llm == "unset":
            llm, model, kw = self._llm_spec
            self._llm = get_llm(llm, model, **kw)
            if self.verbose and self._llm is not None:
                print(f"Using local LLM: {self._llm.name}")
        return self._llm  # type: ignore[return-value]

    def _engine(self) -> OCREngine:
        if self._ocr_engine is None:
            self._ocr_engine = OCREngine(self.ocr, lang=self.lang)
        return self._ocr_engine

    def read(self, source: Any, force_ocr: bool = False, strong: bool = False) -> Document:
        """Read a document (OCR when needed) without extracting anything."""
        if isinstance(source, Document):
            return source
        if isinstance(source, str) and "\n" in source:  # file names never contain new lines
            return document_from_text(source)
        return read_document(source, ocr=self.ocr, dpi=self.dpi if not strong else max(self.dpi, 400),
                             lang=self.lang, force_ocr=force_ocr, strong_preprocess=strong,
                             _engine=None if self.ocr is False else self._engine)

    # ------------------------------------------------------------------ public API
    def extract(self, source: Any, fields: Any = None, template: str | None = None,
                tables: bool | None = None) -> ExtractionResult | ExtractionResults:
        """Extract fields from a file, a folder, a list of files, an image or raw text.

        ``fields`` can be a list of names (``["vendor", "total", "GSTIN"]``), a
        dict ``{name: description}``, or :class:`Field` objects. Without
        ``fields`` the template is used ("auto" detects it). One file gives an
        :class:`ExtractionResult`; a folder or list gives
        :class:`ExtractionResults` (one row per document).
        """
        paths = _expand(source)
        if paths is None:
            return self._extract_one(source, fields, template, tables)
        results = []
        iterator: Iterable = paths
        if len(paths) > 1:
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(paths, desc="Extracting", unit="doc", disable=not self.verbose)
            except ImportError:
                pass
        for p in iterator:
            results.append(self._extract_one(p, fields, template, tables))
        return ExtractionResults(results)

    def ask(self, source: Any, question: str) -> dict:
        """Ask a free question about a document. Needs the local LLM.

        Returns ``{"answer", "evidence", "grounded"}``: the answer, the line it
        came from, and whether that line really is in the document.
        """
        doc = self.read(source)
        llm = self.llm
        if llm is None:
            raise RuntimeError("ask() needs a local LLM. Install Ollama and run: "
                               "ollama pull qwen3:4b-instruct-2507-q4_K_M")
        prompt = (f"DOCUMENT:\n{_clip(doc.text, self.max_chars)}\n\nQUESTION: {question}\n\n"
                  'Answer in JSON: {"answer": "...", "evidence": "the exact line(s) from the document '
                  'that support the answer"}. Use null for answer if the document does not say.')
        out = parse_json(llm.complete(prompt, {"type": "object", "properties": {
            "answer": {"type": ["string", "null"]}, "evidence": {"type": ["string", "null"]}},
            "required": ["answer", "evidence"]}, SYSTEM_PROMPT))
        ev = out.get("evidence") or ""
        return {"answer": out.get("answer"), "evidence": ev,
                "grounded": bool(ev) and _grounded_text(ev, doc.text) >= 0.8}

    def classify(self, source: Any) -> str | None:
        """Which template fits the document (invoice, receipt, resume ...)."""
        return detect_template(self.read(source).text)[0]

    # ------------------------------------------------------------------ core
    def _extract_one(self, source: Any, fields: Any, template: str | None,
                     tables: bool | None) -> ExtractionResult:
        t0 = time.time()
        if isinstance(source, str) and "\n" in source:
            name = "<text>"
        else:
            name = str(source) if isinstance(source, (str, Path)) else "<image>"
        res = ExtractionResult(name)
        try:
            doc = self.read(source)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
            res.error = f"{type(e).__name__}: {e}"
            if fields is not None:
                res.fields = {make_field(f).name: FieldResult(notes=["document could not be read"])
                              for f in _field_list(fields)}
            return res
        res.document = doc
        res.ocr_used = doc.ocr_used

        specs = self._field_specs(doc, fields, template, res)
        llm = self.llm
        res.llm = llm.name if llm else None

        best = self._read_fields(doc, specs, llm)
        res.fields = best
        self._check(res, specs, doc)

        # ---- self-correction rounds
        for _ in range(self.retries):
            weak = [f for f in specs if self._weak(res.fields[f.name], f)]
            if not weak:
                break
            if doc.ocr_used:
                try:
                    doc2 = self.read(source, force_ocr=True, strong=True)
                    second = self._read_fields(doc2, weak, llm)
                    for f in weak:
                        if second[f.name].confidence > res.fields[f.name].confidence:
                            second[f.name].notes.append("read again with stronger image clean-up")
                            res.fields[f.name] = second[f.name]
                except Exception:  # noqa: BLE001
                    pass
            if llm is not None:
                still = [f for f in weak if self._weak(res.fields[f.name], f)]
                if still:
                    self._llm_retry(doc, still, res, llm)
            self._check(res, specs, doc)

        do_tables = self.tables if tables is None else tables
        if do_tables:
            kinds = []
            spec = TEMPLATES.get(res.template or "")
            if spec and spec.get("tables"):
                kinds = [spec["tables"]]
            elif res.template is None:
                kinds = ["line_items", "transactions"]
            for k in kinds:
                rows = extract_table(doc, k, self.dayfirst)
                if rows:
                    res.tables[k] = rows
            self._check_tables(res)
        if not specs:
            res.extra = key_values(doc)
        for f in specs:
            fr = res.fields[f.name]
            if fr.value is None and f.type == "text" and f.name.lower() == "currency":
                cur = T.detect_currency(doc.text)
                if cur:
                    res.fields[f.name] = fr = FieldResult(cur, 0.8, "rules", notes=["from currency signs"])
            fr.needs_review = (fr.value is not None and fr.confidence < self.min_confidence) or \
                (fr.value is None and f.required)
            if fr.value is None and f.required and "required field not found" not in fr.notes:
                fr.notes.append("required field not found")
        res.seconds = round(time.time() - t0, 2)
        return res

    def _field_specs(self, doc: Document, fields: Any, template: str | None,
                     res: ExtractionResult) -> list[Field]:
        if fields is None:
            tpl = template
            if tpl in (None, "auto"):
                tpl, _ = detect_template(doc.text)
            res.template = tpl
            if tpl is None:
                warnings.warn(f"{Path(res.source).name}: could not tell what kind of document this "
                              "is; returning every 'Label: value' pair. Pass fields=[...] or "
                              f"template= one of {list(TEMPLATES)}.", stacklevel=4)
                return []
            return template_fields(tpl)
        specs = [make_field(f) for f in _field_list(fields)]
        if template and template != "auto":
            res.template = template
            known = {f.name for f in template_fields(template)}
            for f in specs:
                f.required = f.name in known and f.name in TEMPLATES[template].get("required", [])
        else:
            res.template = detect_template(doc.text)[0]
        return specs

    def _weak(self, fr: FieldResult, f: Field) -> bool:
        return fr.confidence < self.min_confidence and (fr.value is not None or f.required)

    # ---- rules + LLM fusion
    def _read_fields(self, doc: Document, specs: list[Field], llm: LLM | None) -> dict[str, FieldResult]:
        rule = {f.name: rule_candidates(doc, f, self.dayfirst) for f in specs}
        llm_vals: dict[str, Any] = {}
        if llm is not None and specs:
            try:
                llm_vals = self._ask_llm(doc, specs, llm)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Local LLM call failed ({e}); using rules only for this document.",
                              stacklevel=3)
        out = {}
        for f in specs:
            out[f.name] = self._fuse(f, rule[f.name], llm_vals.get(f.name, _MISSING),
                                     doc, llm is not None and bool(llm_vals))
        return out

    def _ask_llm(self, doc: Document, specs: list[Field], llm: LLM,
                 feedback: dict[str, str] | None = None) -> dict[str, Any]:
        props, lines = {}, []
        for f in specs:
            is_list = f.type == "list"
            props[f.name] = ({"type": ["array", "null"], "items": {"type": "string"}} if is_list
                             else {"type": ["string", "null"]})
            hint = {"date": "a date, as printed", "amount": "a number as printed, e.g. 1,234.50",
                    "gstin": "15-character GSTIN", "pan": "10-character PAN", "email": "e-mail",
                    "phone": "phone number", "list": "list of short strings",
                    "section": "the full text of that section"}.get(f.type, "")
            desc = f.description or f.labels[0]
            lines.append(f'- "{f.name}": {desc}' + (f" ({hint})" if hint else ""))
            if feedback and f.name in feedback:
                lines.append(f"    NOTE: {feedback[f.name]}")
        schema = {"type": "object", "properties": props, "required": list(props)}
        prompt = (f"DOCUMENT ({len(doc.pages)} page(s)"
                  f"{', read by OCR' if doc.ocr_used else ''}):\n"
                  f"<<<\n{_clip(doc.text, self.max_chars)}\n>>>\n\n"
                  f"Extract these fields:\n" + "\n".join(lines) +
                  "\n\nReturn one JSON object with exactly these keys. Copy values as printed; "
                  "null when absent.")
        return parse_json(llm.complete(prompt, schema, SYSTEM_PROMPT))

    def _fuse(self, f: Field, cands: list[Candidate], llm_raw: Any, doc: Document,
              llm_used: bool) -> FieldResult:
        best = cands[0] if cands else None
        llm_val, llm_ok, llm_ground = None, False, 0.0
        if llm_raw is not _MISSING and llm_raw not in (None, "", [], "null", "N/A", "n/a"):
            llm_val = T.normalize(f.type, llm_raw, dayfirst=self.dayfirst)
            llm_ok = llm_val is not None
            if llm_ok:
                llm_ground = _grounded(f, llm_raw, llm_val, doc, self.dayfirst)
        if best is not None and llm_ok and _same(f, best.value, llm_val):
            conf = 1 - (1 - best.score) * (1 - 0.75 * max(llm_ground, 0.5))
            return FieldResult(best.value, round(min(conf, 0.99), 3), "rules+llm", best.raw, best.page,
                               notes=[])
        if best is not None and llm_ok:
            # disagreement: trust whichever is grounded and stronger
            if llm_ground >= 0.9 and best.score < 0.8:
                return FieldResult(llm_val, round(0.55 + 0.2 * llm_ground * (1 - best.score), 3), "llm",
                                   str(llm_raw), _page_of(str(llm_raw), doc),
                                   notes=[f"rules read {best.value!r} instead"])
            return FieldResult(best.value, round(best.score * (0.8 if llm_ground >= 0.9 else 0.9), 3),
                               "rules", best.raw, best.page, notes=[f"LLM read {llm_val!r} instead"])
        if best is not None:
            score = best.score * (0.9 if llm_used and llm_raw in (None, "", []) else 1.0)
            notes = ["LLM found nothing"] if llm_used and llm_raw in (None, "", []) else []
            return FieldResult(best.value, round(score, 3), "rules", best.raw, best.page, notes=notes)
        if llm_ok:
            conf = 0.72 * llm_ground if f.type not in ("section", "list", "text", "address") \
                else 0.5 + 0.25 * llm_ground
            notes = [] if llm_ground >= 0.9 else ["not found word-for-word in the document"]
            return FieldResult(llm_val, round(conf, 3), "llm", str(llm_raw), _page_of(str(llm_raw), doc),
                               notes=notes)
        if llm_raw not in (_MISSING, None, "", []) and not llm_ok:
            return FieldResult(None, 0.0, "none", str(llm_raw),
                               notes=[f"LLM gave {llm_raw!r}, which is not a valid {f.type}"])
        return FieldResult(None, 0.0, "none", notes=["not found"])

    def _llm_retry(self, doc: Document, weak: list[Field], res: ExtractionResult, llm: LLM) -> None:
        feedback = {}
        for f in weak:
            fr = res.fields[f.name]
            why = "; ".join(fr.notes) or "low confidence"
            feedback[f.name] = (f"A first reading gave {fr.value!r} ({why}). Look again carefully"
                                f"{' near the label ' + repr(f.labels[0]) if f.labels else ''}.")
        try:
            vals = self._ask_llm(doc, weak, llm, feedback)
        except Exception:  # noqa: BLE001
            return
        for f in weak:
            if f.name not in vals:
                continue
            new = self._fuse(f, rule_candidates(doc, f, self.dayfirst), vals[f.name], doc, True)
            if new.confidence > res.fields[f.name].confidence:
                new.notes.append("corrected on a second look")
                res.fields[f.name] = new

    # ---- cross-checks
    def _check(self, res: ExtractionResult, specs: list[Field], doc: Document) -> None:
        res.checks = [c for c in res.checks if c.get("kind") == "table"]
        F = res.fields

        def val(k: str) -> float | None:
            v = F.get(k)
            return v.value if v is not None and isinstance(v.value, (int, float)) else None

        def mark(names: list[str], ok: bool, label: str, detail: str) -> None:
            res.checks.append({"name": label, "ok": ok, "detail": detail, "kind": "fields"})
            for n in names:
                if n not in F or F[n].value is None:
                    continue
                if ok:
                    F[n].confidence = round(max(F[n].confidence, 0.97), 3)
                    F[n].notes = [x for x in F[n].notes if "check" not in x]
                else:
                    F[n].confidence = round(min(F[n].confidence, 0.6), 3)
                    msg = f"check failed: {label}"
                    if msg not in F[n].notes:
                        F[n].notes.append(msg)

        total, sub = val("total"), val("subtotal")
        tax = val("tax")
        parts = [val(k) for k in ("cgst", "sgst", "igst") if val(k) is not None]
        if tax is None and parts:
            tax = sum(parts)
        if parts and "tax" in F and F["tax"].value is None:
            F["tax"] = FieldResult(round(sum(parts), 2), 0.75, "computed",
                                   notes=["computed as CGST + SGST + IGST"])
        if parts and val("tax") is not None and F["tax"].source != "computed":
            s = sum(parts)
            mark(["tax", "cgst", "sgst", "igst"], _close(s, val("tax")), "CGST + SGST + IGST = tax",
                 f"{s:,.2f} vs {val('tax'):,.2f}")
        if total is not None and sub is not None:
            adj = (val("shipping") or 0) - (val("discount") or 0)
            if tax is not None:
                ok = _close(sub + tax + adj, total) or _close(sub + adj, total)
                mark(["subtotal", "tax", "total"] + [k for k in ("cgst", "sgst", "igst") if k in F], ok,
                     "subtotal + tax = total", f"{sub:,.2f} + {tax:,.2f} vs {total:,.2f}")
            elif _close(sub + adj, total):
                mark(["subtotal", "total"], True, "subtotal = total", f"{sub:,.2f}")
        elif sub is None and total is not None and tax is not None and "subtotal" in F:
            F["subtotal"] = FieldResult(round(total - tax, 2), 0.6, "computed",
                                        notes=["not printed clearly; computed as total - tax"])
        elif total is None and sub is not None and tax is not None and "total" in F:
            F["total"] = FieldResult(round(sub + tax, 2), 0.6, "computed",
                                     notes=["not printed clearly; computed as subtotal + tax"])
        ob, cb = val("opening_balance"), val("closing_balance")
        cr, dr = val("total_credits"), val("total_debits")
        if None not in (ob, cb, cr, dr):
            mark(["opening_balance", "closing_balance", "total_credits", "total_debits"],
                 _close(ob + cr - dr, cb), "opening + credits - debits = closing",
                 f"{ob + cr - dr:,.2f} vs {cb:,.2f}")
        for a, b in (("invoice_date", "due_date"), ("date", "due_date"), ("admission_date", "discharge_date"),
                     ("issue_date", "expiry_date")):
            if a in F and b in F and F[a].value and F[b].value:
                if str(F[b].value) < str(F[a].value):
                    mark([a, b], False, f"{a} before {b}", f"{F[a].value} > {F[b].value}")
        for k, fr in F.items():
            if isinstance(fr.value, str) and k.endswith("gstin") and fr.value and T.valid_gstin(fr.value):
                if not any("checksum" in n for n in fr.notes):
                    fr.confidence = round(max(fr.confidence, 0.9), 3)

    def _check_tables(self, res: ExtractionResult) -> None:
        F = res.fields
        items = res.tables.get("line_items") or []
        amounts = [r["amount"] for r in items if r.get("amount") is not None]
        if amounts:
            s = sum(amounts)
            for k in ("subtotal", "total"):
                fr = F.get(k)
                if fr is not None and isinstance(fr.value, (int, float)) and _close(s, fr.value):
                    res.checks.append({"name": f"line items add up to {k}", "ok": True,
                                       "detail": f"{s:,.2f}", "kind": "table"})
                    fr.confidence = round(max(fr.confidence, 0.97), 3)
                    break
            else:
                tgt = F.get("subtotal") or F.get("total")
                if tgt is not None and isinstance(tgt.value, (int, float)):
                    res.checks.append({"name": "line items add up to subtotal", "ok": False,
                                       "detail": f"{s:,.2f} vs {tgt.value:,.2f}", "kind": "table"})
        tx = res.tables.get("transactions") or []
        for fname, col in (("total_credits", "credit"), ("total_debits", "debit")):
            fr = F.get(fname)
            if fr is not None and fr.value is None and tx:
                F[fname] = FieldResult(round(sum(r.get(col) or 0 for r in tx), 2), 0.8, "computed",
                                       notes=[f"sum of the {col} column"])
        ob, cb = (F.get("opening_balance"), F.get("closing_balance"))
        cr_, dr_ = F.get("total_credits"), F.get("total_debits")
        if all(x is not None and isinstance(x.value, (int, float)) for x in (ob, cb, cr_, dr_)):
            ok = _close(ob.value + cr_.value - dr_.value, cb.value)
            res.checks.append({"name": "opening + credits - debits = closing", "ok": ok,
                               "detail": f"{ob.value + cr_.value - dr_.value:,.2f} vs {cb.value:,.2f}",
                               "kind": "table"})
            for x in (ob, cb, cr_, dr_):
                x.confidence = round(max(x.confidence, 0.97) if ok else min(x.confidence, 0.6), 3)
        if len(tx) >= 2 and all("balance" in r for r in tx):
            bad = 0
            for prev, cur in zip(tx, tx[1:]):
                if None in (prev.get("balance"), cur.get("balance")):
                    continue
                exp = prev["balance"] + (cur.get("credit") or 0) - (cur.get("debit") or 0)
                cur["check_ok"] = _close(exp, cur["balance"])
                bad += not cur["check_ok"]
            res.checks.append({"name": "running balance", "ok": bad == 0,
                               "detail": f"{bad} of {len(tx) - 1} rows do not add up", "kind": "table"})


# --------------------------------------------------------------------------- helpers

_MISSING = object()


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1.0, 0.005 * abs(b))


def _same(f: Field, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 0.011
        except (TypeError, ValueError):
            return False
    if isinstance(a, list) or isinstance(b, list):
        sa = {str(x).lower() for x in (a if isinstance(a, list) else [a])}
        sb = {str(x).lower() for x in (b if isinstance(b, list) else [b])}
        return len(sa & sb) >= 0.6 * max(len(sa), len(sb), 1)
    na, nb = _norm(str(a)), _norm(str(b))
    if na == nb:
        return True
    if f.type in ("text", "name", "address", "section"):
        return SequenceMatcher(None, na, nb).ratio() >= 0.88 or (len(na) > 3 and (na in nb or nb in na))
    return False


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _grounded(f: Field, raw: Any, value: Any, doc: Document, dayfirst: bool) -> float:
    """1.0 when the value is printed in the document, lower when only similar text is."""
    text = doc.text
    if f.type in ("amount", "number", "integer"):
        for r, _, _ in T.find_amounts(text):
            v = T.parse_amount(r)
            if v is not None and abs(abs(v) - abs(float(value))) < 0.011:
                return 1.0
        return 0.0
    if f.type == "date":
        for r, _, _ in T.find_dates(text):
            if T.parse_date(r, dayfirst) == value:
                return 1.0
        return 0.0
    if isinstance(value, list):
        if not value:
            return 0.0
        return sum(_grounded_text(str(v), text) >= 0.85 for v in value) / len(value)
    if f.type in ("gstin", "pan", "ifsc", "email", "account_number", "id", "phone"):
        compact = _norm(T.fix_digits(text)) + _norm(text)
        return 1.0 if _norm(str(value)) in compact or _norm(str(raw)) in compact else \
            _grounded_text(str(raw), text)
    return _grounded_text(str(raw), text)


def _grounded_text(snippet: str, text: str) -> float:
    a = _norm(snippet)
    if not a:
        return 0.0
    b = _norm(text)
    if a in b:
        return 1.0
    sm = SequenceMatcher(None, b, a, autojunk=False)
    matched = sum(bl.size for bl in sm.get_matching_blocks())
    return round(matched / len(a), 3) if len(a) < 400 else 0.5


def _page_of(raw: str, doc: Document) -> int | None:
    key = _norm(raw)[:20]
    for p in doc.pages:
        if key and key in _norm(p.text):
            return p.number
    return None


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return text[:head] + "\n...\n" + text[-(limit - head):]


def _field_list(fields: Any) -> list:
    if isinstance(fields, dict):
        return [(k, v) if isinstance(v, str) else dict(v, name=k) if isinstance(v, dict) else k
                for k, v in fields.items()]
    if isinstance(fields, (str, Field)):
        return [fields]
    return list(fields)


def _expand(source: Any) -> list[Path] | None:
    if isinstance(source, (list, tuple)):
        out = []
        for s in source:
            sub = _expand(s)
            out.extend(sub if sub is not None else [s])
        return out
    if isinstance(source, (str, Path)):
        if isinstance(source, str) and "\n" in source:
            return None
        p = Path(source)
        if p.is_dir():
            files = sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in SUPPORTED_EXTENSIONS
                           and not x.name.startswith((".", "~$")))
            if not files:
                raise FileNotFoundError(f"No documents found in {p}")
            return files
        if any(ch in str(source) for ch in "*?["):
            import glob

            return sorted(Path(x) for x in glob.glob(str(source), recursive=True))
    return None


def extract(source: Any, fields: Any = None, template: str | None = None, *, llm: Any = "auto",
            model: str = "auto", ocr: Any = "auto", **kwargs: Any) -> ExtractionResult | ExtractionResults:
    """Extract fields from documents: invoices, receipts, bank statements, resumes, forms, IDs.

    >>> import gurulearn as gl
    >>> inv = gl.extract("invoices/", fields=["vendor", "date", "total", "GSTIN"])
    >>> inv.to_excel("invoices.xlsx")           # uncertain cells highlighted
    >>> r = gl.extract("bill.jpg", template="gst_invoice")
    >>> r["total"], r.fields["total"].confidence
    >>> gl.extract("cv.pdf", fields={"notice_period": "How soon they can join"})

    Works offline. Scans and photos are read with a small CPU OCR model.
    Fields without a clear label are read by a local LLM through Ollama when
    it is running (``ollama pull qwen3:4b-instruct-2507-q4_K_M``); otherwise
    the built-in layout rules are used. See :class:`DocumentAgent` for options.
    """
    tables = kwargs.pop("tables", None)
    agent = DocumentAgent(llm=llm, model=model, ocr=ocr, **kwargs)
    return agent.extract(source, fields=fields, template=template, tables=tables)
