"""
Document extraction: invoices, receipts, bank statements and resumes -> Excel.

Makes 10 sample "scanned" documents (with the right answers), extracts them,
and reports how many fields were read correctly.

    pip install "gurulearn[extract]"
    # optional, for free-form fields:  ollama pull qwen3:4b-instruct-2507-q4_K_M
    python document_extraction.py
"""

import json
from pathlib import Path

import gurulearn as gl
from gurulearn.docai import make_samples

folder = Path("sample_documents")
truth = make_samples(folder, n=10, scanned=True)

results = gl.extract(folder)                     # template detected per document
print(results.summary())
results.to_excel("extracted.xlsx")               # one row per document + tables + review sheet
print("\nSaved extracted.xlsx")

# how many fields match the truth?
right = total = 0
for t in truth:
    r = results[t["file"]]
    for field, want in t["fields"].items():
        got = r.get(field)
        total += 1
        if isinstance(want, list):
            ok = {str(x).lower() for x in got or []} == {x.lower() for x in want}
        elif isinstance(want, float):
            ok = isinstance(got, float) and abs(got - want) < 0.01
        else:
            ok = str(got).lower() == str(want).lower()
        right += ok
        if not ok:
            print(f"  {t['file']}: {field} = {got!r}, expected {want!r}")
print(f"{right}/{total} fields exactly right")

# your own fields, in plain words
r = gl.extract(folder / "00_invoice.png", fields=["vendor", "Grand Total", "payment_terms"])
print(json.dumps(r.values, indent=2))
