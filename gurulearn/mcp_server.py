"""
Local tools for AI assistants (Model Context Protocol server).

    pip install "gurulearn[mcp]"
    gurulearn mcp --root path/to/data

An assistant connected to this server can check data, train models, predict,
forecast, find unusual rows and extract fields from documents. The work runs on
this computer and files are never uploaded by gurulearn; the assistant sees only
what a tool returns (summaries, metrics and at most ``MAX_ROWS`` rows).

Safety: tools read files inside ``root`` only (no URLs, databases or paths that
lead outside). Saved models are Python pickles, so ``predict`` opens only
models that this server trained itself, kept in ``~/.gurulearn/models``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

MAX_ROWS = 50


class Tools:
    """The tools themselves, usable (and testable) without an MCP client."""

    def __init__(self, root: str | Path = ".", models: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"--root {root} is not a folder")
        self.models = Path(models) if models else Path.home() / ".gurulearn" / "models"

    # -- helpers
    def _path(self, path: str) -> Path:
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise ValueError(f"{path} is outside the allowed folder {self.root}")
        if not full.exists():
            raise ValueError(f"{path} does not exist in {self.root}")
        return full

    def _read(self, path: str):
        from .io import read

        full = self._path(path)
        if not full.is_file():
            raise ValueError(f"{path} is a folder; give a table file")
        return read(full)

    def _model_path(self, name: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,63}", name):
            raise ValueError("model_name may use letters, digits, - and _ only")
        return self.models / f"{name}.joblib"

    @staticmethod
    def _rows(df, n: int = MAX_ROWS) -> list[dict[str, Any]]:
        return json.loads(df.head(min(n, MAX_ROWS)).to_json(orient="records", date_format="iso"))

    # -- tools
    def list_files(self, folder: str = ".") -> dict[str, Any]:
        """List the files in the data folder (or one of its sub-folders)."""
        base = self._path(folder)
        items = sorted(p for p in base.iterdir() if not p.name.startswith("."))
        return {"folder": str(base), "files": [
            {"path": str(p.relative_to(self.root)), "folder": p.is_dir(),
             "size_kb": None if p.is_dir() else round(p.stat().st_size / 1024, 1)}
            for p in items[:500]]}

    def check_data(self, path: str, target: str | None = None,
                   test_path: str | None = None) -> dict[str, Any]:
        """Find problems in a table before training on it: columns that leak the answer, IDs,
        duplicates, text used for numbers, class imbalance, drift against test_path, and more.
        Returns a health score, the issues with advice, and a profile of each column. Use this
        first, and pass target (the column to predict) whenever there is one."""
        from .doctor import check

        test = self._read(test_path) if test_path else None
        return _plain(check(self._read(path), target, test=test).to_dict())

    def train_model(self, path: str, target: str, model_name: str, task: str = "auto",
                    metric: str | None = None,
                    drop_columns: list[str] | None = None) -> dict[str, Any]:
        """Train the best model that predicts target from the other columns and keep it as
        model_name for predict. task is auto, classification, regression, text or forecast.
        metric says what "best" means for tables, such as recall, f1, roc_auc or mae.
        Returns scores on held-out rows and what drives the predictions. If possible_leaks is
        not empty, the scores can't be trusted: ask whether those columns are known in advance,
        or train again with them in drop_columns."""
        from .loader import auto

        out = self._model_path(model_name)
        options: dict[str, Any] = {}
        if metric:
            options["metric"] = metric
        if drop_columns:
            options["drop_columns"] = drop_columns
        if options and task == "auto":
            task = "tabular"
        model = auto(self._read(path), target=target, task=task, **options)
        model.save(out)
        summary = model.summary()
        result = {"model_name": model_name, "type": summary.get("type"), "model": summary.get("model"),
                  "target": target, "possible_leaks": summary.get("possible_leaks", [])}
        if summary.get("type") == "tabular":
            result.update(task=summary["task"], test_metrics=_plain(model.evaluate()), cleaning=model.cleaning_,
                          drivers=self._rows(model.explain(top_n=8, method="permutation")))
        else:
            result["test_metrics"] = {k: v for k, v in (summary.get("metrics") or {}).items()
                                      if isinstance(v, (int, float))}
        return result

    def predict(self, model_name: str, path: str | None = None,
                rows: list[dict[str, Any]] | None = None, horizon: int | None = None) -> dict[str, Any]:
        """Predict with a model from train_model, for the rows of a table file or for rows given
        directly as a list of {column: value}. For a forecast model give horizon (steps ahead)."""
        import pandas as pd

        from .loader import load

        file = self._model_path(model_name)
        if not file.exists():
            known = sorted(p.stem for p in self.models.glob("*.joblib")) if self.models.exists() else []
            raise ValueError(f"No model named {model_name}. Trained so far: {known}")
        model = load(file)
        if model.gurulearn_type == "forecast":
            out = model.predict(horizon=horizon)
        else:
            if (path is None) == (rows is None):
                raise ValueError("Give either path or rows")
            out = self._read(path) if path else pd.DataFrame(rows)
            if model.gurulearn_type == "text":
                column = getattr(model, "text_column", None)
                texts = out[column] if column in out.columns else out.iloc[:, 0]
                out["prediction"] = model.predict(texts.astype(str).tolist())
            else:
                out["prediction"] = model.predict(out)
        return {"count": len(out), "shown": min(len(out), MAX_ROWS), "rows": self._rows(out)}

    def find_unusual_rows(self, path: str, top: int = 10,
                          drop_columns: list[str] | None = None) -> dict[str, Any]:
        """Find the most unusual rows of a table (possible fraud, faults or typing errors), with
        the columns that make each one unusual. No labels are needed."""
        from .anomaly import AnomalyDetector

        df = self._read(path).drop(columns=drop_columns or [], errors="ignore")
        top = max(1, min(top, MAX_ROWS))
        detector = AnomalyDetector(verbose=False).fit(df)
        why = detector.explain(df, n=top).set_index("row")["unusual_columns"]
        found = []
        for index, row in detector.top_anomalies(df, n=top).iterrows():
            record = json.loads(row.to_json(date_format="iso"))
            found.append({"row_number": int(index), "unusual_columns": why.get(index, ""), **record})
        return {"rows_checked": len(df), "unusual_rows": found}

    def extract_document(self, path: str, fields: list[str] | None = None,
                         template: str | None = None) -> dict[str, Any]:
        """Read fields from an invoice, receipt, bank statement, resume or form (PDF, scan, photo or
        Word), or from every document in a folder. fields is a list such as ["vendor", "total"];
        template is invoice, gst_invoice, receipt, bank_statement, resume, purchase_order, id_card
        or medical_bill. Leave both out to detect it. Fields with needs_review should be checked
        by a person."""
        from .docai import extract
        from .docai.result import ExtractionResults

        result = extract(str(self._path(path)), fields=fields, template=template)
        documents = list(result) if isinstance(result, ExtractionResults) else [result]
        out = [json.loads(json.dumps(d.to_dict(details=True), default=str)) for d in documents[:MAX_ROWS]]
        return {"count": len(documents), "documents": out}

    ALL = ("list_files", "check_data", "train_model", "predict", "find_unusual_rows", "extract_document")


def _plain(value: Any) -> Any:
    """Turn NumPy numbers, dates and the like into plain JSON values."""

    def default(x: Any) -> Any:
        return x.item() if hasattr(x, "item") else str(x)

    return json.loads(json.dumps(value, default=default))


def _quiet(method, error: type[Exception]):
    """Keep stdout clean (it carries the protocol), report errors in words, pass on warnings."""

    @functools.wraps(method)
    def run(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            try:
                out = method(*args, **kwargs)
            except Exception as exc:
                raise error(f"{type(exc).__name__}: {exc}") from exc
        notes = list(dict.fromkeys(str(w.message) for w in caught
                                   if issubclass(w.category, UserWarning) and "gurulearn" in w.filename
                                   or w.category.__name__ == "DataLeakageWarning"))
        return {**out, "warnings": notes} if notes else out

    return run


def _tool_error() -> type[Exception]:
    """The exception whose message the assistant is allowed to see."""
    try:
        from mcp.server.mcpserver.exceptions import ToolError  # mcp >= 2
    except ImportError:
        from mcp.server.fastmcp.exceptions import ToolError  # mcp 1.x
    return ToolError


def build_server(root: str | Path = ".", models: str | Path | None = None) -> Any:
    """Create the MCP server object (works with version 1 and 2 of the ``mcp`` package)."""
    try:
        from mcp.server import MCPServer as Server  # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server  # mcp 1.x
        except ImportError as e:
            raise ImportError('The MCP server needs: pip install "gurulearn[mcp]"') from e
    tools = Tools(root, models)
    server = Server("gurulearn", instructions=(
        "Local machine learning on the user's own files. Run check_data before train_model. "
        f"Paths are relative to {tools.root}."))
    error = _tool_error()
    for name in Tools.ALL:
        server.tool()(_quiet(getattr(tools, name), error))
    return server


def serve_mcp(root: str | Path = ".") -> None:
    """Run the server on stdin/stdout, which is how assistants start it."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    build_server(root).run()


__all__ = ["Tools", "build_server", "serve_mcp"]
