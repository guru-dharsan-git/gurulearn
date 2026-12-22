"""
Command line tool.

    gurulearn check data.csv --target churn --min-score 70
    gurulearn train data.csv --target churn -o model.joblib --report report.html
    gurulearn predict model.joblib new.csv -o predictions.csv
    gurulearn extract invoices/ -o invoices.xlsx
    gurulearn extract bill.jpg --fields vendor date total GSTIN
    gurulearn samples demo_docs/ -n 10
    gurulearn mcp --root data/          (tools for AI assistants)

``check`` exits with 0 when the data is fine, 1 when it has problems and 2 when
it could not be read, so it can guard a CI pipeline or a commit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings


def _parser() -> argparse.ArgumentParser:
    from . import __version__

    p = argparse.ArgumentParser(prog="gurulearn", description="gurulearn command line tools")
    p.add_argument("--version", action="version", version=f"gurulearn {__version__}")
    sub = p.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="find problems in a dataset; fails when there are any (for CI)")
    c.add_argument("files", nargs="+", help="tables: CSV, Excel, Parquet, JSON ...")
    c.add_argument("-t", "--target", help="column you want to predict (enables leakage checks)")
    c.add_argument("--test", help="test or new data to compare with (drift, overlap)")
    c.add_argument("--fail-on", default="critical", choices=["critical", "warning", "info", "never"],
                   help="lowest severity that fails the check (default: critical)")
    c.add_argument("--min-score", type=int, help="also fail below this health score (0-100)")
    c.add_argument("--ignore", default="", help="comma-separated check names to accept, e.g. id_column")
    c.add_argument("--json", action="store_true", help="print machine-readable JSON")
    c.add_argument("--report", help="write an HTML report (one file only)")
    c.add_argument("--fix", metavar="OUT.csv", help="write the repaired data (one file only)")

    t = sub.add_parser("train", help="train the right model for a table and save it")
    t.add_argument("data", help="CSV, Excel, Parquet, JSON ...")
    t.add_argument("-t", "--target", required=True, help="column to predict")
    t.add_argument("-o", "--output", default="model.joblib", help="where to save the model")
    t.add_argument("--task", default="auto",
                   choices=["auto", "classification", "regression", "text", "forecast"])
    t.add_argument("--metric", help="what 'best' means, e.g. recall, f1, roc_auc, mae (tables only)")
    t.add_argument("--drop", default="", help="comma-separated columns to ignore (tables only)")
    t.add_argument("--time-budget", type=float, help="seconds for comparing models (tables only)")
    t.add_argument("--report", help="write an HTML report")

    r = sub.add_parser("predict", help="use a saved model on new data")
    r.add_argument("model", help="file written by 'gurulearn train' (only open models you trust)")
    r.add_argument("data", nargs="?", help="new rows (not needed for forecasts)")
    r.add_argument("-o", "--output", help="write a CSV (default: print the first rows)")

    e = sub.add_parser("extract", help="extract fields from documents (PDF, images, Word, text)")
    e.add_argument("source", nargs="+", help="files or folders")
    e.add_argument("-f", "--fields", nargs="+", help="field names, e.g. vendor date total GSTIN")
    e.add_argument("-t", "--template", default=None,
                   help="invoice, gst_invoice, receipt, bank_statement, resume, purchase_order, "
                        "id_card, medical_bill (default: detect)")
    e.add_argument("-o", "--output", help="write .xlsx, .csv or .json (default: print)")
    e.add_argument("--llm", default="auto", help="auto, ollama, lmstudio, llamacpp, openai or none")
    e.add_argument("--model", default="auto", help="LLM model name (default: best installed)")
    e.add_argument("--ocr", default="auto", help="auto, rapidocr, tesseract or none")
    e.add_argument("--us-dates", action="store_true", help="read 03/04/2026 as March 4")
    e.add_argument("--min-confidence", type=float, default=0.7)
    e.add_argument("-v", "--verbose", action="store_true")

    s = sub.add_parser("samples", help="write sample documents (with answers) to try extraction")
    s.add_argument("folder")
    s.add_argument("-n", type=int, default=10)
    s.add_argument("--clean", action="store_true", help="no scan noise")

    m = sub.add_parser("mcp", help="give AI assistants local gurulearn tools (MCP server)")
    m.add_argument("--root", default=".", help="only files in this folder can be read (default: here)")
    return p


def _split(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def _annotation(text: str) -> str:
    """Escape text for a GitHub Actions workflow command."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _check(a: argparse.Namespace) -> int:
    from .doctor import check

    if len(a.files) > 1 and (a.report or a.fix):
        print("gurulearn check: --report and --fix need exactly one file", file=sys.stderr)
        return 2
    on_github = os.environ.get("GITHUB_ACTIONS") == "true"
    code, results, summary = 0, [], []
    for path in a.files:
        try:
            checkup = check(path, a.target, test=a.test)
        except Exception as exc:
            print(f"gurulearn check: {path}: {exc}", file=sys.stderr)
            if on_github:
                print(f"::error title=gurulearn check::{_annotation(f'{path}: {exc}')}", file=sys.stderr)
            code = 2
            continue
        problems = checkup.failures(a.fail_on, a.min_score, _split(a.ignore))
        if problems:
            code = max(code, 1)
        if a.json:
            results.append({"file": path, "passed": not problems, "problems": problems,
                            **checkup.to_dict()})
        else:
            print(f"{path}\n{checkup}")
            print("\nPASSED" if not problems else "\nFAILED\n" + "\n".join(f"  - {x}" for x in problems))
        if on_github:
            for problem in problems:
                print(f"::error title=gurulearn check::{_annotation(f'{path}: {problem}')}", file=sys.stderr)
        summary.append(f"### {'❌' if problems else '✅'} {path}: {checkup.score}/100\n\n```\n{checkup}\n```\n")
        if a.report:
            checkup.report(a.report)
        if a.fix:
            checkup.fix().to_csv(a.fix, index=False)
            print(f"Repaired data written to {a.fix}", file=sys.stderr)
    if a.json:
        print(json.dumps(results, indent=2, default=str))
    if on_github and os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("\n".join(summary))
    return code


def _train(a: argparse.Namespace) -> int:
    from .loader import auto

    options = {}
    if a.metric:
        options["metric"] = a.metric
    if a.drop:
        options["drop_columns"] = _split(a.drop)
    if a.time_budget is not None:
        options["time_budget"] = a.time_budget
    if options and a.task == "auto":
        a.task = "tabular"
    model = auto(a.data, target=a.target, task=a.task, **options)
    model.save(a.output)
    print(f"Saved to {a.output}")
    if a.report:
        print(f"Report: {model.report(a.report)}")
    return 0


def _predict(a: argparse.Namespace) -> int:
    from .io import read
    from .loader import load

    model = load(a.model)
    kind = getattr(model, "gurulearn_type", "")
    if kind == "forecast":
        out = model.predict()
    else:
        if not a.data:
            print("gurulearn predict: this model needs a data file", file=sys.stderr)
            return 2
        out = read(a.data)
        if kind == "anomaly":
            out = model.predict(out)
        elif kind == "tabular":
            out["prediction"] = model.predict(out)
        elif kind == "text":
            column = getattr(model, "text_column", None)
            texts = out[column] if column in out.columns else out.iloc[:, 0]
            out["prediction"] = model.predict(texts.astype(str).tolist())
        else:
            print(f"gurulearn predict: use Python for {kind or 'this kind of'} models", file=sys.stderr)
            return 2
    if a.output:
        out.to_csv(a.output, index=False)
        print(f"Wrote {len(out)} rows to {a.output}")
    else:
        print(out.head(20).to_string(index=False))
    return 0


def _extract(a: argparse.Namespace) -> int:
    from .docai import DocumentAgent
    from .docai.result import ExtractionResults

    if not a.verbose:
        warnings.filterwarnings("ignore", module="gurulearn")
    agent = DocumentAgent(llm=False if a.llm in ("none", "false", "off") else a.llm, model=a.model,
                          ocr=False if a.ocr in ("none", "false", "off") else a.ocr,
                          dayfirst=not a.us_dates, min_confidence=a.min_confidence,
                          verbose=a.verbose)
    src = a.source if len(a.source) > 1 else a.source[0]
    res = agent.extract(src, fields=a.fields, template=a.template)
    if not isinstance(res, ExtractionResults):
        res = ExtractionResults([res])
    if a.output:
        out = a.output.lower()
        if out.endswith((".xlsx", ".xls")):
            res.to_excel(a.output)
        elif out.endswith(".csv"):
            res.to_csv(a.output)
        else:
            res.to_json(a.output)
        n_rev = sum(1 for r in res if r.needs_review)
        print(f"Saved {len(res)} document(s) to {a.output}" +
              (f" ({n_rev} need a look: see the 'review' sheet / needs_review)" if n_rev else ""))
    else:
        print(res.summary())
    return 1 if res.errors else 0


def _samples(a: argparse.Namespace) -> int:
    from .docai import make_samples

    truth = make_samples(a.folder, n=a.n, scanned=not a.clean)
    print(f"Wrote {len(truth)} documents and truth.json to {a.folder}")
    return 0


def _mcp(a: argparse.Namespace) -> int:
    from .mcp_server import serve_mcp

    serve_mcp(a.root)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may not know ✖ or ≥
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = _parser()
    a = p.parse_args(argv)
    if a.cmd is None:
        p.print_help()
        return 0
    commands = {"check": _check, "train": _train, "predict": _predict, "extract": _extract,
                "samples": _samples, "mcp": _mcp}
    try:
        return commands[a.cmd](a)
    except (ValueError, KeyError, FileNotFoundError, ImportError) as exc:
        print(f"gurulearn {a.cmd}: {exc.args[0] if isinstance(exc, KeyError) else exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
