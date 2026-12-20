"""
Command line tool.

    gurulearn extract invoices/ -o invoices.xlsx
    gurulearn extract bill.jpg --fields vendor date total GSTIN
    gurulearn extract statements/ --template bank_statement -o out.json
    gurulearn samples demo_docs/ -n 10
"""

from __future__ import annotations

import argparse
import sys
import warnings


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    p = argparse.ArgumentParser(prog="gurulearn", description="gurulearn command line tools")
    p.add_argument("--version", action="version", version=f"gurulearn {__version__}")
    sub = p.add_subparsers(dest="cmd")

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

    a = p.parse_args(argv)
    if a.cmd == "extract":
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
    if a.cmd == "samples":
        from .docai import make_samples

        truth = make_samples(a.folder, n=a.n, scanned=not a.clean)
        print(f"Wrote {len(truth)} documents and truth.json to {a.folder}")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
