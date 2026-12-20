# Document intelligence: pull fields out of any document

`gl.extract` reads invoices, GST bills, receipts, bank statements, resumes, ID
cards, purchase orders, medical bills and any form, whether it is a digital PDF,
a scanned PDF, a phone photo, a Word file or plain text. It returns clean values
with a confidence score for each one, and exports them to Excel, CSV or JSON.

Everything runs on your own computer. Nothing is uploaded anywhere.

```bash
pip install "gurulearn[extract]"
```

```python
import gurulearn as gl

inv = gl.extract("invoices/", fields=["vendor", "invoice_date", "total", "GSTIN"])
inv.to_excel("invoices.xlsx")      # unsure cells highlighted, plus a 'review' sheet

r = gl.extract("bill.jpg", template="gst_invoice")
r["total"]                          # 5369.0
r.fields["total"]                   # 5369.0 (99%, rules+llm)
r.line_items                        # DataFrame of the item table
r.needs_review                      # fields a person should look at
```

## How it gets fields right

1. **Read.** Digital PDFs use their text layer, which is exact. Scans and photos go
   through [RapidOCR](https://github.com/RapidAI/RapidOCR) (PP-OCR models, about
   15 MB, runs on any CPU). Pages are straightened, and every word keeps its
   position on the page. Tesseract is used instead if that is what you have.
2. **Layout rules.** Each field is found by its printed label, whether the value
   is beside the label ("Invoice No: 123"), to its right in another column, or on
   the line below. Labels are matched fuzzily, so OCR slips like `Inv0ice N0` still
   match. Values that identify themselves (GSTIN, PAN, IFSC, e-mail, phone) are
   found by pattern. About 80 common business fields already know their usual
   labels, and any other name works too.
3. **Local LLM** (optional). Fields with no fixed label, such as "warranty
   period" or "candidate's last employer", are read by a small model running in
   [Ollama](https://ollama.com). All fields are asked in one call, with JSON-only
   output.
4. **Checks.** Every answer is checked:
    - The value must really be printed in the document, so an LLM can't invent one.
    - Dates and amounts must parse, and GSTINs must pass their checksum (OCR
      slips like `I` for `1` are repaired with it).
    - Subtotal + tax = total, CGST + SGST + IGST = tax, line items add up to the
      subtotal, opening + credits - debits = closing, every running balance adds
      up, and the due date is after the invoice date.
5. **Second look.** Weak fields are read again: the page is OCR'd again with
   stronger clean-up, and the LLM is asked again about just those fields and
   told what was wrong.
6. **Confidence.** When the rules and the LLM agree, or a sum checks out,
   confidence goes up. Anything below `min_confidence` (0.7) is flagged for
   review.

On the bundled sample set of 20 noisy scans (tilted, blurred, JPEG, with no LLM),
99% of fields and 55 of 56 table rows come out exactly right. Try it yourself:

```bash
gurulearn samples demo/ -n 20          # writes documents + truth.json
gurulearn extract demo/ -o demo.xlsx
```

## The local LLM

```bash
# install Ollama from https://ollama.com, then:
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

The default is **Qwen3-4B-Instruct-2507**, which is Apache 2.0 licensed (fine
for commercial use). It's a 2.5 GB download and runs on an ordinary 8 GB laptop
without a GPU. When `model="auto"` it uses the best model you already have. On a
4 GB machine use `model="qwen3:1.7b"`.

If Ollama isn't running, `gl.extract` still works, using the rules alone. Other
local servers work too:

```python
gl.extract("x.pdf", llm="lmstudio", model="qwen3-4b-instruct-2507")   # LM Studio
gl.extract("x.pdf", llm="llamacpp")                                   # llama.cpp server
gl.extract("x.pdf", llm=my_function)                                  # any prompt -> str
gl.extract("x.pdf", llm=False)                                        # rules only
```

## Fields

```python
gl.extract(doc, fields=["vendor", "total", "GSTIN"])                  # names
gl.extract(doc, fields={"notice_period": "How soon the candidate can join"})
gl.extract(doc, fields=[{"name": "policy_no", "labels": ["Policy #", "Pol. No"],
                         "type": "id", "required": True}])
```

Types are guessed from the name (`*_date` is a date, `total`/`tax`/`amount`
are amounts, and so on). The types are: `text, name, address, id, amount,
number, integer, percent, date, gstin, pan, ifsc, email, phone, url,
account_number, list, section`.

## Templates

| template | fields | table |
|---|---|---|
| `invoice` | vendor, invoice no/date, due date, customer, PO, subtotal, tax, total, currency | line items |
| `gst_invoice` | + vendor/customer GSTIN, place of supply, CGST, SGST, IGST, amount in words | line items |
| `receipt` | merchant, date, time, receipt no, subtotal, tax, total, payment method | items |
| `bank_statement` | bank, holder, account no, IFSC, period, opening/closing balance, total credits/debits | transactions |
| `resume` | name, email, phone, LinkedIn, GitHub, summary, skills, experience, education ... | |
| `purchase_order`, `id_card`, `medical_bill` | see `gl.docai.TEMPLATES` | |

If you leave `template` out, it is detected. A document that fits no template
gives every printed `Label: value` pair in `result.extra`.

## Ask questions

```python
agent = gl.DocumentAgent()            # keeps the OCR and LLM loaded between files
agent.ask("contract.pdf", "What is the notice period?")
# {'answer': '60 days', 'evidence': 'Either party may terminate with 60 days notice', 'grounded': True}
```

## Options

`gl.extract(source, fields=None, template=None, llm="auto", model="auto",
ocr="auto", lang="en", dayfirst=True, min_confidence=0.7, retries=1,
tables=True, dpi=300)`

* `dayfirst=False` reads `03/04/2026` as March 4 (US).
* `ocr="tesseract"` uses Tesseract instead (`lang="hin"` and others).
* `source` can be a file, a folder, a glob, a list, a PIL image, or raw text.
