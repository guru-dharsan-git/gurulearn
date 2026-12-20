"""Tests for document intelligence (gl.extract / DocumentAgent)."""

import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec

import pytest

from gurulearn.docai import DocumentAgent, ExtractionResults, extract, make_samples
from gurulearn.docai import types as T
from gurulearn.docai.agent import _same
from gurulearn.docai.fields import detect_template, make_field
from gurulearn.docai.llm import OllamaLLM, get_llm, parse_json

HAS_OCR = find_spec("rapidocr") is not None or find_spec("rapidocr_onnxruntime") is not None
needs_ocr = pytest.mark.skipif(not HAS_OCR, reason="no OCR engine installed")

INVOICE_TEXT = """\
Sharma Traders Pvt Ltd
12, Industrial Estate, Chennai
GSTIN: 33ABCPS1234K1Z{chk}                                  TAX INVOICE
                                                Invoice No: INV-2026-0042
                                                Invoice Date: 05/03/2026
                                                Due Date: 04/04/2026
Bill To:
Acme Retail Pvt Ltd
Buyer GSTIN: 29AAACA1111B1Z{chk2}

Description                  HSN     Qty     Rate        Amount
A4 Copier Paper              4802    10      285.00      2,850.00
LED Tube Light 20W           8539    5       340.00      1,700.00

                                     Subtotal            Rs. 4,550.00
                                     CGST @ 9%           Rs. 409.50
                                     SGST @ 9%           Rs. 409.50
                                     Grand Total         Rs. 5,369.00
Payment Terms: Net 30 days
"""


def _invoice_text():
    g1 = "33ABCPS1234K1Z"
    g2 = "29AAACA1111B1Z"
    return INVOICE_TEXT.format(chk=T.gstin_checksum(g1), chk2=T.gstin_checksum(g2)), \
        g1 + T.gstin_checksum(g1), g2 + T.gstin_checksum(g2)


# --------------------------------------------------------------------------- types

@pytest.mark.parametrize("raw,want", [
    ("₹ 1,23,456.50", 123456.5), ("Rs. 5,369.00", 5369.0), ("$7,921.91", 7921.91),
    ("1.234,56", 1234.56), ("(500.00)", -500.0), ("1,200/-", 1200.0), ("12O.5O", 120.5),
    ("18.998.18", 18998.18),
])
def test_parse_amount(raw, want):
    assert T.parse_amount(raw) == pytest.approx(want)


@pytest.mark.parametrize("raw,want", [
    ("05/03/2026", "2026-03-05"), ("5-Mar-2026", "2026-03-05"), ("March 3, 2026", "2026-03-03"),
    ("2026-03-05", "2026-03-05"), ("03 April2026", "2026-04-03"), ("O5.03.2026", "2026-03-05"),
])
def test_parse_date(raw, want):
    assert T.parse_date(raw) == want


def test_parse_date_us():
    assert T.parse_date("03/04/2026", dayfirst=False) == "2026-03-04"


def test_gstin_checksum_and_ocr_repair():
    _, g1, _ = _invoice_text()
    assert T.valid_gstin(g1)
    assert T.normalize_gstin(g1) == g1
    broken = g1.replace("1234", "I234")      # OCR read 1 as I in a digit position
    assert T.normalize_gstin(broken) == g1
    assert not T.valid_gstin(g1[:-1] + ("A" if g1[-1] != "A" else "B"))


def test_ids_and_contacts():
    assert T.normalize_pan("ABCPS1234K") == "ABCPS1234K"
    assert T.normalize_pan("ABCPS l234K".replace(" ", "")) == "ABCPS1234K"
    assert T.normalize_ifsc("HDFC0001296") == "HDFC0001296"
    assert T.normalize_email("rahul.verma@gmail.comPhone") == "rahul.verma@gmail.com"
    assert T.normalize_phone("+91 98765 43210") == "+919876543210"
    assert T.normalize_id("Sl-2023-1418") == "SI-2023-1418"


def test_make_field_guesses():
    assert make_field("GSTIN").type == "gstin"
    assert make_field("grand_total").type == "amount"
    assert "grand total" in make_field("total").labels
    assert make_field("delivery_deadline_date").type == "date"
    assert make_field("tax_rate").type == "percent"
    f = make_field({"name": "notice_period", "description": "How soon they can join",
                    "labels": ["notice period"]})
    assert f.description and "notice period" in f.labels


# --------------------------------------------------------------------------- rules on text

def test_extract_from_text_layout():
    text, g1, g2 = _invoice_text()
    r = extract(text, template="gst_invoice", llm=False)
    assert r.template == "gst_invoice"
    assert r["vendor"] == "Sharma Traders Pvt Ltd"
    assert r["invoice_number"] == "INV-2026-0042"
    assert r["invoice_date"] == "2026-03-05"
    assert r["vendor_gstin"] == g1
    assert r["customer_gstin"] == g2
    assert r["customer"] == "Acme Retail Pvt Ltd"
    assert r["subtotal"] == 4550.0 and r["total"] == 5369.0
    assert r["cgst"] == 409.5 and r["sgst"] == 409.5
    assert r["tax"] == pytest.approx(819.0)       # computed from CGST + SGST
    assert any(c["ok"] and "total" in c["name"] for c in r.checks)
    assert len(r.tables["line_items"]) == 2
    assert r.tables["line_items"][0]["amount"] == 2850.0


def test_custom_fields_and_auto_template():
    text, _, _ = _invoice_text()
    r = extract(text, fields=["Invoice No", "Grand Total", "due_date", "payment_terms"], llm=False)
    assert r["Invoice No"] == "INV-2026-0042"
    assert r["Grand Total"] == 5369.0
    assert r["due_date"] == "2026-04-04"
    assert r["payment_terms"] == "Net 30 days"
    assert detect_template(text)[0] == "gst_invoice"


def test_missing_field_is_flagged_not_invented():
    text, _, _ = _invoice_text()
    r = extract(text, fields=["vendor", "po_number"], llm=False)
    assert r["po_number"] is None
    assert r.fields["po_number"].confidence == 0


def test_unknown_document_returns_key_values():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = extract("Applicant: Meena R\nRoll No: 4471\nCourse: B.Sc Physics\n", llm=False)
    assert r.extra["roll_no"] == "4471"
    assert r.extra["applicant"] == "Meena R"


# --------------------------------------------------------------------------- LLM fusion

def _fake_llm(answers):
    def fn(prompt):
        return json.dumps(answers)
    return fn


def test_llm_agreement_raises_confidence():
    text, _, _ = _invoice_text()
    rules_only = extract(text, fields=["vendor"], llm=False)
    both = extract(text, fields=["vendor"], llm=_fake_llm({"vendor": "Sharma Traders Pvt Ltd"}))
    assert both.fields["vendor"].source == "rules+llm"
    assert both.fields["vendor"].confidence > rules_only.fields["vendor"].confidence


def test_llm_fills_free_form_field_and_hallucination_is_flagged():
    text, _, _ = _invoice_text()
    r = extract(text, fields=["what_is_sold", "warranty"],
                llm=_fake_llm({"what_is_sold": "A4 Copier Paper", "warranty": "2 years parts"}))
    assert r["what_is_sold"] == "A4 Copier Paper"
    assert r.fields["what_is_sold"].source == "llm"
    assert not r.fields["what_is_sold"].needs_review
    # 'warranty' is not printed anywhere: kept, but low confidence and flagged
    assert r.fields["warranty"].needs_review
    assert any("not found" in n for n in r.fields["warranty"].notes)


def test_llm_invalid_value_rejected():
    text, _, _ = _invoice_text()
    r = extract(text, fields=["delivery_date"], llm=_fake_llm({"delivery_date": "next week"}))
    assert r["delivery_date"] is None


def test_llm_amount_must_be_printed():
    text, _, _ = _invoice_text()
    r = extract(text, fields=["total"], llm=_fake_llm({"total": "5,400.00"}))
    assert r["total"] == 5369.0            # rules (printed) beat an ungrounded LLM number
    assert r.fields["total"].source == "rules"


def test_ask_with_callable_llm():
    text, _, _ = _invoice_text()
    agent = DocumentAgent(llm=_fake_llm({"answer": "Net 30 days",
                                         "evidence": "Payment Terms: Net 30 days"}))
    out = agent.ask(text, "When is payment due?")
    assert out["answer"] == "Net 30 days" and out["grounded"]


def test_parse_json_tolerates_chatter():
    assert parse_json('Sure!\n```json\n{"a": 1, "b": [1,2,],}\n```') == {"a": 1, "b": [1, 2]}
    assert parse_json("<think>hmm</think>{\"x\": \"y\"}") == {"x": "y"}
    assert parse_json("no json here") == {}


class _FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "llama3.2:3b"}, {"name": "qwen3:4b-instruct-2507-q4_K_M"}]})
        else:
            self._send({"version": "0.13.0"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert req["stream"] is False and req["options"]["temperature"] == 0
        props = list(req["format"]["properties"])
        self._send({"message": {"content": json.dumps({k: "INV-2026-0042" if "invoice" in k else None
                                                       for k in props})}})


def test_ollama_client_against_fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        host = f"http://127.0.0.1:{srv.server_port}"
        llm = OllamaLLM(model="auto", host=host)
        assert llm.name == "qwen3:4b-instruct-2507-q4_K_M"      # preferred permissive model picked
        assert get_llm("ollama", host=host) is not None
        text, _, _ = _invoice_text()
        r = DocumentAgent(llm=llm).extract(text, fields=["invoice_number", "customer"])
        assert r["invoice_number"] == "INV-2026-0042"
        assert r.fields["invoice_number"].source == "rules+llm"
        assert r.llm == llm.name
    finally:
        srv.shutdown()
        srv.server_close()


def test_auto_llm_without_ollama_falls_back(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert get_llm("auto") is None
    with pytest.raises(RuntimeError):
        get_llm("ollama")


# --------------------------------------------------------------------------- exports

def test_exports(tmp_path):
    text, _, _ = _invoice_text()
    r = extract(text, template="gst_invoice", llm=False)
    js = json.loads(r.to_json(tmp_path / "r.json"))
    assert js["fields"]["total"]["value"] == 5369.0
    df = r.to_dataframe(confidence=True)
    assert df.loc[0, "total"] == 5369.0 and "total_confidence" in df
    if find_spec("openpyxl"):
        path = r.to_excel(tmp_path / "r.xlsx")
        import openpyxl

        wb = openpyxl.load_workbook(path)
        assert {"documents", "line_items", "review"} <= set(wb.sheetnames)


def test_batch_keeps_going_after_a_bad_file(tmp_path):
    text, _, _ = _invoice_text()
    (tmp_path / "a.txt").write_text(text)
    (tmp_path / "b.pdf").write_bytes(b"not really a pdf")
    res = extract(tmp_path, fields=["total"], llm=False)
    assert isinstance(res, ExtractionResults) and len(res) == 2
    assert res["a.txt"]["total"] == 5369.0
    assert res["b.pdf"].error
    assert len(res.errors) == 1


def test_cli(tmp_path, capsys):
    from gurulearn.cli import main

    text, _, _ = _invoice_text()
    (tmp_path / "inv.txt").write_text(text)
    out = tmp_path / "out.json"
    assert main(["extract", str(tmp_path / "inv.txt"), "-f", "total", "vendor", "--llm", "none",
                 "-o", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data[0]["fields"]["total"]["value"] == 5369.0


def test_package_exports():
    import gurulearn as gl

    assert gl.extract is extract
    assert gl.DocumentAgent is DocumentAgent


# --------------------------------------------------------------------------- OCR end to end

@needs_ocr
def test_scanned_samples_accuracy(tmp_path):
    truth = make_samples(tmp_path, n=5, scanned=True, seed=3)
    agent = DocumentAgent(llm=False)
    good = total = 0
    for t in truth:
        r = agent.extract(tmp_path / t["file"], fields=list(t["fields"]), template=t["template"])
        assert r.ocr_used
        for k, v in t["fields"].items():
            total += 1
            good += (v is None and r.get(k) is None) or _same(make_field(k), r.get(k), v)
    assert good / total >= 0.9, f"{good}/{total}"


@needs_ocr
def test_image_object_input():
    from PIL import Image, ImageDraw

    from gurulearn.docai.samples import _font

    img = Image.new("RGB", (900, 260), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 40), "Receipt No: 88123", fill="black", font=_font(36))
    d.text((30, 130), "Total: Rs. 1,250.00", fill="black", font=_font(36))
    r = extract(img, fields=["receipt_number", "total"], llm=False)
    assert r["receipt_number"] == "88123" and r["total"] == 1250.0


@pytest.mark.skipif(find_spec("reportlab") is None or find_spec("pdfplumber") is None,
                    reason="needs reportlab + pdfplumber")
def test_digital_pdf_uses_text_layer(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    p = tmp_path / "inv.pdf"
    c = canvas.Canvas(str(p), pagesize=A4)
    W, H = A4
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, H - 50, "Bright Future Consulting LLC")
    c.setFont("Helvetica", 10)
    c.drawString(W - 220, H - 80, "Invoice #")
    c.drawRightString(W - 40, H - 80, "BF-10293")
    c.drawString(W - 220, H - 94, "Date")
    c.drawRightString(W - 40, H - 94, "March 3, 2026")
    c.drawString(380, H - 300, "Balance Due")
    c.drawRightString(W - 40, H - 300, "$7,921.91")
    c.save()
    r = extract(p, fields=["vendor", "invoice_number", "date", "total"], llm=False, ocr=False,
                dayfirst=False)
    assert not r.ocr_used
    assert r.values == {"vendor": "Bright Future Consulting LLC", "invoice_number": "BF-10293",
                        "date": "2026-03-03", "total": 7921.91}
