"""Results of an extraction: per field value + confidence + why, and exports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


@dataclass
class FieldResult:
    value: Any = None
    confidence: float = 0.0
    source: str = "none"          # rules / llm / rules+llm / computed / none
    raw: str | None = None        # text as printed on the page
    page: int | None = None
    needs_review: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:
        flag = " ⚠" if self.needs_review else ""
        return f"{self.value!r} ({self.confidence:.0%}, {self.source}){flag}"


class ExtractionResult:
    """What was read from one document.

    ``result["total"]`` gives the value, ``result.fields["total"]`` the full
    :class:`FieldResult` (confidence, page, raw text, notes).
    """

    def __init__(self, source: str, template: str | None = None):
        self.source = source
        self.template = template
        self.fields: dict[str, FieldResult] = {}
        self.tables: dict[str, list[dict]] = {}
        self.extra: dict[str, str] = {}      # every 'Label: value' pair on the page
        self.document = None
        self.error: str | None = None
        self.ocr_used = False
        self.llm: str | None = None
        self.checks: list[dict] = []
        self.seconds: float = 0.0

    # ---- access
    def __getitem__(self, name: str) -> Any:
        return self.fields[name].value

    def get(self, name: str, default: Any = None) -> Any:
        f = self.fields.get(name)
        return default if f is None or f.value is None else f.value

    def __contains__(self, name: str) -> bool:
        return name in self.fields

    @property
    def values(self) -> dict[str, Any]:
        return {k: v.value for k, v in self.fields.items()}

    @property
    def confidence(self) -> dict[str, float]:
        return {k: round(v.confidence, 3) for k, v in self.fields.items()}

    @property
    def needs_review(self) -> list[str]:
        return [k for k, v in self.fields.items() if v.needs_review]

    @property
    def ok(self) -> bool:
        return self.error is None and not self.needs_review

    @property
    def text(self) -> str:
        return self.document.text if self.document is not None else ""

    @property
    def line_items(self) -> pd.DataFrame:
        return pd.DataFrame(self.tables.get("line_items", []))

    @property
    def transactions(self) -> pd.DataFrame:
        return pd.DataFrame(self.tables.get("transactions", []))

    # ---- export
    def to_dict(self, details: bool = False) -> dict:
        d: dict[str, Any] = {"source": self.source, "template": self.template}
        if details:
            d["fields"] = {k: v.to_dict() for k, v in self.fields.items()}
            d["checks"] = self.checks
            d["needs_review"] = self.needs_review
            d["ocr_used"] = self.ocr_used
            d["llm"] = self.llm
        else:
            d.update(self.values)
        if self.tables:
            d["tables"] = self.tables
        if self.error:
            d["error"] = self.error
        return d

    def to_json(self, path: str | Path | None = None, details: bool = True, indent: int = 2) -> str:
        s = json.dumps(self.to_dict(details=details), indent=indent, ensure_ascii=False, default=str)
        if path:
            Path(path).write_text(s, encoding="utf-8")
        return s

    def to_dataframe(self, confidence: bool = False) -> pd.DataFrame:
        return ExtractionResults([self]).to_dataframe(confidence=confidence)

    def to_excel(self, path: str | Path) -> Path:
        return ExtractionResults([self]).to_excel(path)

    def to_csv(self, path: str | Path) -> Path:
        return ExtractionResults([self]).to_csv(path)

    def summary(self) -> str:
        lines = [f"{Path(self.source).name}  ({self.template or 'custom'}"
                 f"{', OCR' if self.ocr_used else ''}{', ' + self.llm if self.llm else ''})"]
        if self.error:
            lines.append(f"  ERROR: {self.error}")
        width = max((len(k) for k in self.fields), default=5)
        for k, v in self.fields.items():
            flag = "  ⚠ " + "; ".join(v.notes) if v.needs_review and v.notes else ("  ⚠" if v.needs_review else "")
            lines.append(f"  {k:<{width}}  {str(v.value)[:60]!s:<40} {v.confidence:>5.0%}  {v.source}{flag}")
        for name, rows in self.tables.items():
            lines.append(f"  [{name}: {len(rows)} rows]")
        for c in self.checks:
            lines.append(f"  check {'✓' if c['ok'] else '✗'} {c['name']}: {c['detail']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr style='background:{'#fff3cd' if v.needs_review else 'white'}'><td>{k}</td>"
            f"<td>{_esc(v.value)}</td><td>{v.confidence:.0%}</td><td>{v.source}</td>"
            f"<td>{_esc('; '.join(v.notes))}</td></tr>" for k, v in self.fields.items())
        return (f"<b>{_esc(Path(self.source).name)}</b> ({self.template or 'custom'})"
                f"<table><tr><th>field</th><th>value</th><th>confidence</th><th>from</th>"
                f"<th>notes</th></tr>{rows}</table>")


def _esc(v: Any) -> str:
    import html

    return html.escape("" if v is None else str(v))


class ExtractionResults:
    """Results for many documents; exports one row per document."""

    def __init__(self, results: list[ExtractionResult]):
        self.results = results

    def __iter__(self) -> Iterator[ExtractionResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, i: int | str) -> ExtractionResult:
        if isinstance(i, str):
            for r in self.results:
                if r.source == i or Path(r.source).name == i:
                    return r
            raise KeyError(i)
        return self.results[i]

    @property
    def needs_review(self) -> list[tuple[str, str]]:
        return [(r.source, f) for r in self.results for f in r.needs_review]

    @property
    def errors(self) -> list[tuple[str, str]]:
        return [(r.source, r.error) for r in self.results if r.error]

    def to_dataframe(self, confidence: bool = False) -> pd.DataFrame:
        rows = []
        for r in self.results:
            row: dict[str, Any] = {"file": Path(r.source).name}
            for k, v in r.fields.items():
                row[k] = ", ".join(map(str, v.value)) if isinstance(v.value, list) else v.value
                if confidence:
                    row[f"{k}_confidence"] = round(v.confidence, 3)
            if r.extra and not r.fields:
                row.update(r.extra)
            row["needs_review"] = ", ".join(r.needs_review)
            if r.error:
                row["error"] = r.error
            rows.append(row)
        return pd.DataFrame(rows)

    def table(self, name: str = "line_items") -> pd.DataFrame:
        frames = []
        for r in self.results:
            rows = r.tables.get(name) or []
            if rows:
                df = pd.DataFrame(rows)
                df.insert(0, "file", Path(r.source).name)
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        self.to_dataframe().to_csv(path, index=False)
        return path

    def to_json(self, path: str | Path | None = None, details: bool = True, indent: int = 2) -> str:
        s = json.dumps([r.to_dict(details=details) for r in self.results], indent=indent,
                       ensure_ascii=False, default=str)
        if path:
            Path(path).write_text(s, encoding="utf-8")
        return s

    def to_excel(self, path: str | Path) -> Path:
        """Excel workbook: a 'documents' sheet (uncertain cells highlighted,
        confidence in cell comments), one sheet per table, and a 'review' sheet."""
        path = Path(path)
        try:
            import openpyxl  # noqa: F401
            from openpyxl.comments import Comment
            from openpyxl.styles import Font, PatternFill
            from openpyxl.utils import get_column_letter
        except ImportError as e:
            raise ImportError("Excel export needs openpyxl: pip install openpyxl") from e
        df = self.to_dataframe()
        review = [{"file": Path(r.source).name, "field": k, "value": str(v.value),
                   "confidence": round(v.confidence, 3), "page": v.page, "printed_as": v.raw,
                   "notes": "; ".join(v.notes)}
                  for r in self.results for k, v in r.fields.items() if v.needs_review]
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="documents", index=False)
            table_names = sorted({n for r in self.results for n in r.tables})
            for n in table_names:
                self.table(n).to_excel(xw, sheet_name=n[:31], index=False)
            pd.DataFrame(review, columns=["file", "field", "value", "confidence", "page",
                                          "printed_as", "notes"]).to_excel(
                xw, sheet_name="review", index=False)
            ws = xw.sheets["documents"]
            yellow = PatternFill("solid", fgColor="FFF3CD")
            red = PatternFill("solid", fgColor="F8D7DA")
            cols = list(df.columns)
            for i, r in enumerate(self.results, start=2):
                for k, v in r.fields.items():
                    if k not in cols:
                        continue
                    cell = ws.cell(row=i, column=cols.index(k) + 1)
                    if v.value is None and v.needs_review:
                        cell.fill = red
                    elif v.needs_review:
                        cell.fill = yellow
                    note = f"confidence {v.confidence:.0%} ({v.source})"
                    if v.notes:
                        note += "\n" + "\n".join(v.notes)
                    cell.comment = Comment(note, "gurulearn")
            for sheet in xw.sheets.values():
                for c in sheet[1]:
                    c.font = Font(bold=True)
                for j, col in enumerate(sheet.iter_cols(min_row=1, max_row=min(sheet.max_row, 200)), 1):
                    width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                    sheet.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 8), 60)
                sheet.freeze_panes = "B2"
        return path

    def summary(self) -> str:
        n_rev = sum(1 for r in self.results if r.needs_review)
        n_err = len(self.errors)
        head = (f"{len(self.results)} documents: {len(self.results) - n_rev - n_err} fully confident, "
                f"{n_rev} need a look, {n_err} failed")
        return head + "\n\n" + "\n\n".join(r.summary() for r in self.results)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        return self.to_dataframe()._repr_html_()
