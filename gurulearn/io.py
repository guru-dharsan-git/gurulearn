"""
Read data from (almost) anywhere into a pandas DataFrame, and documents
into plain text chunks.

    >>> import gurulearn as gl
    >>> df = gl.read("sales.xlsx", sheet_name="2024")
    >>> df = gl.read("records.parquet")
    >>> df = gl.read("sqlite:///hospital.db", query="SELECT * FROM visits")
    >>> docs = gl.load_documents("policies/")   # PDFs, Word, text, HTML ...
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

TABLE_READERS = {
    ".csv": "csv", ".tsv": "tsv", ".tab": "tsv", ".txt": "csv",
    ".xlsx": "excel", ".xlsm": "excel", ".xls": "excel", ".ods": "excel",
    ".parquet": "parquet", ".pq": "parquet",
    ".feather": "feather", ".arrow": "feather",
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
    ".pkl": "pickle", ".pickle": "pickle",
    ".h5": "hdf", ".hdf5": "hdf",
    ".xml": "xml", ".html": "html", ".htm": "html",
    ".sav": "spss", ".dta": "stata", ".sas7bdat": "sas", ".xpt": "sas",
}

DOCUMENT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".pdf", ".docx", ".html", ".htm",
    ".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

_SQL_PREFIXES = ("sqlite:", "postgresql", "postgres:", "mysql", "mssql", "oracle",
                 "duckdb:", "snowflake:", "bigquery:", "redshift")


def _missing(package: str, extra: str | None = None) -> ImportError:
    hint = f"pip install {package}" if extra is None else f"pip install {package}  (or gurulearn[{extra}])"
    return ImportError(f"This file type needs the '{package}' package: {hint}")


def read(source: Any, *, query: str | None = None, table: str | None = None,
         **kwargs: Any) -> pd.DataFrame:
    """Load tabular data into a DataFrame.

    ``source`` can be:

    * a DataFrame (returned as a copy), a list of dicts, a dict of columns
      or a NumPy array;
    * a file path or URL: CSV, TSV, Excel, Parquet, Feather, JSON, JSON
      Lines, pickle, HDF5, XML, HTML tables, SPSS, Stata or SAS;
    * a database URL such as ``sqlite:///file.db`` or
      ``postgresql://user:pw@host/db`` together with ``query=`` or
      ``table=`` (needs SQLAlchemy), or an open DB-API connection.

    Extra keyword arguments are passed to the pandas reader.
    """
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, pd.Series):
        return source.to_frame()
    if isinstance(source, (list, tuple)) and (not source or isinstance(source[0], dict)):
        return pd.DataFrame(list(source))
    if isinstance(source, dict):
        return pd.DataFrame(source)
    try:
        import numpy as np

        if isinstance(source, np.ndarray):
            return pd.DataFrame(source)
    except ImportError:  # pragma: no cover
        pass

    # Database connections / URLs
    if hasattr(source, "cursor") or hasattr(source, "execute") and not isinstance(source, (str, Path)):
        sql = query or (f"SELECT * FROM {table}" if table else None)
        if sql is None:
            raise ValueError("Pass query= or table= when reading from a database connection.")
        return pd.read_sql(sql, source, **kwargs)
    if isinstance(source, str) and source.lower().startswith(_SQL_PREFIXES) and "://" in source:
        sql = query or (f"SELECT * FROM {table}" if table else None)
        if sql is None:
            raise ValueError("Pass query= or table= when reading from a database URL.")
        if source.startswith("sqlite:///") and not _has("sqlalchemy"):
            import sqlite3

            with sqlite3.connect(source[len("sqlite:///"):]) as conn:
                return pd.read_sql(sql, conn, **kwargs)
        if not _has("sqlalchemy"):
            raise _missing("sqlalchemy")
        from sqlalchemy import create_engine

        engine = create_engine(source)
        try:
            return pd.read_sql(sql, engine, **kwargs)
        finally:
            engine.dispose()

    if not isinstance(source, (str, Path)):
        raise TypeError(f"Don't know how to read data from {type(source).__name__}")

    text = str(source)
    suffix = Path(text.split("?")[0]).suffix.lower()
    if suffix in (".gz", ".zip", ".bz2", ".xz", ".zst"):
        suffix = Path(Path(text.split("?")[0]).stem).suffix.lower()
    kind = TABLE_READERS.get(suffix, "csv")

    if kind == "csv":
        if "sep" not in kwargs and "delimiter" not in kwargs:
            kwargs["sep"] = None  # sniff , ; | or tab
            kwargs.setdefault("engine", "python")
        return pd.read_csv(source, **kwargs)
    if kind == "tsv":
        return pd.read_csv(source, sep="\t", **kwargs)
    if kind == "excel":
        try:
            return pd.read_excel(source, **kwargs)
        except ImportError as e:
            raise _missing("openpyxl") from e
    if kind == "parquet":
        try:
            return pd.read_parquet(source, **kwargs)
        except ImportError as e:
            raise _missing("pyarrow") from e
    if kind == "feather":
        try:
            return pd.read_feather(source, **kwargs)
        except ImportError as e:
            raise _missing("pyarrow") from e
    if kind == "json":
        try:
            return pd.read_json(source, **kwargs)
        except ValueError:
            with open(source, encoding="utf-8") as f:
                obj = json.load(f)
            return pd.json_normalize(obj)
    if kind == "jsonl":
        return pd.read_json(source, lines=True, **kwargs)
    if kind == "pickle":
        obj = pd.read_pickle(source, **kwargs)
        return obj if isinstance(obj, pd.DataFrame) else pd.DataFrame(obj)
    if kind == "hdf":
        return pd.read_hdf(source, **kwargs)
    if kind == "xml":
        return pd.read_xml(source, **kwargs)
    if kind == "html":
        return pd.read_html(source, **kwargs)[kwargs.pop("table_index", 0)]
    if kind == "spss":
        return pd.read_spss(source, **kwargs)
    if kind == "stata":
        return pd.read_stata(source, **kwargs)
    if kind == "sas":
        return pd.read_sas(source, **kwargs)
    raise ValueError(f"Unsupported file type: {suffix}")  # pragma: no cover


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


# ---------------------------------------------------------------------------
# Documents (for QAAgent and text tasks)
# ---------------------------------------------------------------------------

def _read_pdf(path: Path) -> list[tuple[str, dict[str, Any]]]:
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError as e:
            raise _missing("pypdf", "docs") from e
    reader = PdfReader(str(path))
    return [((page.extract_text() or ""), {"page": i + 1}) for i, page in enumerate(reader.pages)]


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise _missing("python-docx", "docs") from e
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for t in document.tables:
        for row in t.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _read_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?s)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    import html

    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", text)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and sentence breaks."""
    text = re.sub(r"\n{3,}", "\n\n", text or "").strip()
    if not text:
        return []
    if chunk_size <= 0 or len(text) <= chunk_size:
        return [text]
    overlap = max(0, min(overlap, chunk_size // 2))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > chunk_size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _iter_files(source: str | Path | Iterable[str | Path], extensions: set[str]) -> list[Path]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            return sorted(p for p in path.rglob("*")
                          if p.is_file() and p.suffix.lower() in extensions
                          and not any(part.startswith(".") for part in p.relative_to(path).parts))
        if not path.exists():
            raise FileNotFoundError(f"No such file or folder: {path}")
        return [path]
    files: list[Path] = []
    for item in source:
        files.extend(_iter_files(item, extensions))
    return files


def load_documents(
    source: str | Path | Iterable[str | Path],
    chunk_size: int = 1000,
    overlap: int = 150,
    text_columns: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Read documents into a list of ``{"text", "source", ...}`` records.

    Works with a single file, a folder (searched recursively) or a list of
    either. Supports PDF, Word (.docx), text, Markdown, HTML, and tables
    (CSV/Excel/JSON: one record per row). Long text is split into
    overlapping chunks of about ``chunk_size`` characters.
    """
    records: list[dict[str, Any]] = []
    for path in _iter_files(source, DOCUMENT_EXTENSIONS):
        suffix = path.suffix.lower()
        pieces: list[tuple[str, dict[str, Any]]]
        if suffix == ".pdf":
            pieces = _read_pdf(path)
        elif suffix == ".docx":
            pieces = [(_read_docx(path), {})]
        elif suffix in (".html", ".htm"):
            pieces = [(_read_html(path.read_text(encoding="utf-8", errors="ignore")), {})]
        elif suffix in (".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls"):
            df = read(path)
            cols = text_columns or list(df.columns)
            pieces = []
            for i, row in enumerate(df.to_dict(orient="records")):
                body = "\n".join(f"{c}: {row[c]}" for c in cols
                                 if c in row and not _is_na(row[c]) and str(row[c]).strip())
                pieces.append((body, {"row": i}))
        else:
            pieces = [(path.read_text(encoding="utf-8", errors="ignore"), {})]

        for text, meta in pieces:
            for j, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
                rec = {"text": chunk, "source": str(path), "chunk": j}
                rec.update(meta)
                records.append(rec)
    return records


def _is_na(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def detect_folder_kind(path: str | Path) -> str | None:
    """Guess what a folder holds: ``"image"``, ``"audio"``, ``"document"`` or None."""
    path = Path(path)
    if not path.is_dir():
        return None
    counts = {"image": 0, "audio": 0, "document": 0}
    for i, p in enumerate(path.rglob("*")):
        if i > 5000:
            break
        s = p.suffix.lower()
        if s in IMAGE_EXTENSIONS:
            counts["image"] += 1
        elif s in AUDIO_EXTENSIONS:
            counts["audio"] += 1
        elif s in DOCUMENT_EXTENSIONS:
            counts["document"] += 1
    kind, n = max(counts.items(), key=lambda kv: kv[1])
    return kind if n else None


__all__ = ["read", "load_documents", "chunk_text", "detect_folder_kind"]
