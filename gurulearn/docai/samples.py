"""
Make realistic sample documents (with the right answers) to try the
extractor or measure its accuracy: invoices in several layouts, GST bills,
receipts, bank statements and resumes, clean or as noisy "scans".

    >>> from gurulearn.docai import make_samples
    >>> truth = make_samples("samples/", n=10, scanned=True)
    >>> res = gl.extract("samples/")
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .types import gstin_checksum

VENDORS = ["Sharma Traders Pvt Ltd", "Bluewave Technologies LLP", "Annapurna Foods Pvt Ltd",
           "Kaveri Industrial Supplies", "Northstar Logistics Ltd", "Greenleaf Organics",
           "Apex Office Solutions", "Sundaram Electricals", "Metro Medical Stores",
           "Coastal Paints & Hardware", "Lotus Print House", "Zenith Auto Parts Pvt Ltd"]
CUSTOMERS = ["Ravi Kumar Enterprises", "Acme Retail Pvt Ltd", "Priya Textiles", "Delta Hospitals",
             "Orion Software Services", "Meenakshi Stores", "Vertex Builders", "Neha Agencies"]
ITEMS = [("A4 Copier Paper (500 sheets)", 4802, 285.0), ("LED Tube Light 20W", 8539, 340.0),
         ("Basmati Rice 25kg", 1006, 1850.0), ("Ink Cartridge Black", 8443, 1120.0),
         ("PVC Pipe 1 inch", 3917, 95.5), ("Office Chair Ergonomic", 9401, 6499.0),
         ("Paracetamol 500mg (10x10)", 3004, 210.0), ("Wall Putty 40kg", 3214, 760.0),
         ("Network Cable Cat6 (305m)", 8544, 7350.0), ("Brake Pad Set", 8708, 1425.0),
         ("Printing Service - Brochures", 9989, 12.5), ("Courier Charges", 9968, 450.0)]
STATES = {"27": "Maharashtra", "29": "Karnataka", "33": "Tamil Nadu", "07": "Delhi", "24": "Gujarat"}
NAMES = ["Arjun Mehta", "Divya Raghavan", "Karthik Subramanian", "Sneha Kulkarni", "Rahul Verma",
         "Ananya Iyer", "Vikram Singh", "Fatima Shaikh"]
SKILLS = ["Python", "SQL", "Machine Learning", "Excel", "Power BI", "Java", "AWS", "Docker",
          "Tableau", "Communication", "Pandas", "Spark", "React", "Project Management"]
COMPANIES = ["Infosys", "TCS", "Wipro", "Zoho", "Freshworks", "HCLTech", "Accenture", "Flipkart"]


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    try:
        import matplotlib

        base = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        for n in names:
            if (base / n).exists():
                return ImageFont.truetype(str(base / n), size)
    except ImportError:
        pass
    for d in ("/usr/share/fonts/truetype/dejavu", "/Library/Fonts", "C:/Windows/Fonts"):
        for n in names + ["Arial.ttf", "arial.ttf"]:
            if Path(d, n).exists():
                return ImageFont.truetype(str(Path(d, n)), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def make_gstin(rng: random.Random, state: str | None = None) -> str:
    state = state or rng.choice(list(STATES))
    letters = "ABCDEFGHJKLMNPRSTUVWXYZ"
    pan = "".join(rng.choice(letters) for _ in range(3)) + rng.choice("PCF") + rng.choice(letters) + \
        f"{rng.randint(1000, 9999)}" + rng.choice(letters)
    first14 = state + pan + str(rng.randint(1, 9)) + "Z"
    return first14 + gstin_checksum(first14)


def _fmt_date(d: date, style: int) -> str:
    return [d.strftime("%d/%m/%Y"), d.strftime("%d-%b-%Y"), d.strftime("%d %B %Y"),
            d.strftime("%Y-%m-%d"), d.strftime("%d.%m.%Y")][style % 5]


def _money(v: float, rupee: bool = True) -> str:
    s = f"{v:,.2f}"
    return ("Rs. " if rupee else "") + s


class _Canvas:
    def __init__(self, w: int = 1240, h: int = 1754):
        from PIL import Image, ImageDraw

        self.img = Image.new("RGB", (w, h), "white")
        self.d = ImageDraw.Draw(self.img)

    def text(self, xy, s, size=22, bold=False, anchor="la"):
        self.d.text(xy, s, fill="black", font=_font(size, bold), anchor=anchor)

    def line(self, y, x0=80, x1=1160):
        self.d.line([(x0, y), (x1, y)], fill="black", width=2)


def _invoice(rng: random.Random, layout: int, gst: bool) -> tuple[Any, dict, dict]:
    vendor, customer = rng.choice(VENDORS), rng.choice(CUSTOMERS)
    state = rng.choice(list(STATES))
    v_gstin, c_gstin = make_gstin(rng, state), make_gstin(rng)
    inv_no = rng.choice(["INV", "TI", "BL", "SI"]) + f"-{rng.randint(2023, 2026)}-{rng.randint(100, 9999):04d}"
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    due = d + timedelta(days=rng.choice([15, 30, 45]))
    ds = rng.randint(0, 4)
    items = rng.sample(ITEMS, rng.randint(2, 5))
    rows = []
    for name, hsn, price in items:
        q = rng.randint(1, 20)
        rows.append((name, hsn, q, price, round(q * price, 2)))
    sub = round(sum(r[4] for r in rows), 2)
    rate = rng.choice([5, 12, 18])
    intra = rng.random() < 0.6
    tax = round(sub * rate / 100, 2)
    cg = sg = round(tax / 2, 2) if intra else 0.0
    tax = round(cg + sg, 2) if intra else tax
    ig = 0.0 if intra else tax
    total = round(sub + tax, 2)
    c = _Canvas()
    y = 80
    if layout == 0:
        c.text((80, y), vendor, 40, True)
        c.text((80, y + 55), f"{rng.randint(1, 200)}, Industrial Estate, {STATES[state]}", 22)
        if gst:
            c.text((80, y + 85), f"GSTIN: {v_gstin}", 22)
        c.text((1160, y), "TAX INVOICE" if gst else "INVOICE", 36, True, anchor="ra")
        c.text((760, y + 70), f"Invoice No: {inv_no}", 22)
        c.text((760, y + 100), f"Invoice Date: {_fmt_date(d, ds)}", 22)
        c.text((760, y + 130), f"Due Date: {_fmt_date(due, ds)}", 22)
        y += 190
        c.line(y)
        c.text((80, y + 20), "Bill To:", 22, True)
        c.text((80, y + 50), customer, 22)
        if gst:
            c.text((80, y + 80), f"GSTIN: {c_gstin}", 22)
            c.text((760, y + 20), f"Place of Supply: {STATES[state] if intra else 'Karnataka'}", 22)
        y += 130
    else:
        c.text((620, y), "TAX INVOICE" if gst else "INVOICE", 38, True, anchor="ma")
        y += 70
        c.text((80, y), "Sold By", 20, True)
        c.text((80, y + 30), vendor, 30, True)
        if gst:
            c.text((80, y + 72), f"GSTIN {v_gstin}", 22)
        c.text((700, y), "Invoice Number", 20, True)
        c.text((700, y + 30), inv_no, 24)
        c.text((960, y), "Dated", 20, True)
        c.text((960, y + 30), _fmt_date(d, ds), 24)
        y += 130
        c.line(y)
        c.text((80, y + 20), "Billed To", 20, True)
        c.text((80, y + 50), customer, 24)
        if gst:
            c.text((80, y + 82), f"Buyer GSTIN: {c_gstin}", 22)
        c.text((700, y + 20), "Payment Due", 20, True)
        c.text((700, y + 50), _fmt_date(due, ds), 24)
        y += 140
    c.line(y)
    cols = [80, 560, 700, 800, 960] if gst else [80, 620, 760, 960]
    heads = ["Description", "HSN", "Qty", "Rate", "Amount"] if gst else ["Description", "Qty", "Rate", "Amount"]
    for x, h in zip(cols, heads):
        c.text((x, y + 15), h, 22, True)
    y += 55
    c.line(y)
    for name, hsn, q, price, amt in rows:
        y += 15
        vals = [name, str(hsn), str(q), f"{price:,.2f}", f"{amt:,.2f}"] if gst else \
            [name, str(q), f"{price:,.2f}", f"{amt:,.2f}"]
        for x, v in zip(cols, vals):
            c.text((x, y), v, 22)
        y += 30
    y += 20
    c.line(y)
    y += 25
    lab_x, val_x = 760, 1160
    lines = [("Subtotal", sub)]
    if gst and intra:
        lines += [(f"CGST @ {rate / 2:g}%", cg), (f"SGST @ {rate / 2:g}%", sg)]
    elif gst:
        lines += [(f"IGST @ {rate}%", ig)]
    else:
        lines += [(f"Tax @ {rate}%", tax)]
    lines += [("Grand Total" if layout == 0 else "Total Amount Due", total)]
    for lab, v in lines:
        bold = "Total" in lab
        c.text((lab_x, y), lab, 24 if bold else 22, bold)
        c.text((val_x, y), _money(v), 24 if bold else 22, bold, anchor="ra")
        y += 38
    y += 30
    c.text((80, y), "Payment Terms: Net " + str((due - d).days) + " days", 22)
    c.text((80, y + 35), f"Bank: HDFC Bank  A/c No: 5010{rng.randint(10**7, 10**8 - 1)}  IFSC: HDFC000{rng.randint(1000, 9999)}", 20)
    c.text((1160, y + 140), f"For {vendor}", 22, anchor="ra")
    c.text((1160, y + 220), "Authorised Signatory", 20, anchor="ra")
    truth = {"vendor": vendor, "invoice_number": inv_no, "invoice_date": d.isoformat(),
             "due_date": due.isoformat(), "customer": customer, "subtotal": sub, "tax": tax,
             "total": total}
    if gst:
        truth.update({"vendor_gstin": v_gstin, "customer_gstin": c_gstin, "cgst": cg or None,
                      "sgst": sg or None, "igst": ig or None})
    table = {"line_items": [{"description": r[0], "quantity": r[2], "unit_price": r[3], "amount": r[4]}
                            for r in rows]}
    return c.img, truth, table


def _receipt(rng: random.Random) -> tuple[Any, dict, dict]:
    from PIL import Image, ImageDraw

    merchant = rng.choice(["Hotel Saravana Bhavan", "FreshMart Supermarket", "Cafe Mocha",
                           "Apollo Pharmacy", "Reliance Smart Bazaar", "Chai Point"])
    w, h = 620, 1100
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)

    def t(xy, s, size=22, bold=False, anchor="la"):
        d.text(xy, s, fill="black", font=_font(size, bold), anchor=anchor)

    y = 40
    t((w // 2, y), merchant, 30, True, "ma")
    t((w // 2, y + 45), "MG Road, Bengaluru", 20, anchor="ma")
    y += 100
    dt = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    bill = f"{rng.randint(1000, 99999)}"
    t((30, y), f"Bill No: {bill}", 20)
    t((30, y + 30), f"Date: {dt.strftime('%d/%m/%Y')}   Time: {rng.randint(9, 21)}:{rng.randint(10, 59)}", 20)
    y += 80
    t((30, y), "Item", 20, True)
    t((380, y), "Qty", 20, True)
    t((590, y), "Amount", 20, True, "ra")
    y += 35
    items = rng.sample([("Masala Dosa", 90.0), ("Filter Coffee", 40.0), ("Milk 1L", 62.0),
                        ("Bread", 45.0), ("Cappuccino", 180.0), ("Sandwich", 150.0),
                        ("Crocin Tablets", 35.5), ("Rice 5kg", 410.0)], 3)
    sub = 0.0
    for name, p in items:
        q = rng.randint(1, 3)
        sub += q * p
        t((30, y), name, 20)
        t((380, y), str(q), 20)
        t((590, y), f"{q * p:.2f}", 20, anchor="ra")
        y += 32
    sub = round(sub, 2)
    tax = round(sub * 0.05, 2)
    total = round(sub + tax, 2)
    y += 20
    for lab, v, b in (("Sub Total", sub, False), ("GST 5%", tax, False), ("TOTAL", total, True)):
        t((30, y), lab, 24 if b else 20, b)
        t((590, y), f"{v:.2f}", 24 if b else 20, b, "ra")
        y += 36
    pay = rng.choice(["UPI", "Cash", "Card"])
    t((30, y + 10), f"Paid by: {pay}", 20)
    t((w // 2, y + 70), "Thank you! Visit again", 20, anchor="ma")
    truth = {"merchant": merchant, "date": dt.isoformat(), "receipt_number": bill,
             "subtotal": sub, "tax": tax, "total": total, "payment_method": pay}
    return img, truth, {}


def _statement(rng: random.Random) -> tuple[Any, dict, dict]:
    c = _Canvas()
    holder = rng.choice(NAMES)
    acct = f"{rng.randint(10**11, 10**12 - 1)}"
    ifsc = f"SBIN0{rng.randint(10000, 99999):06d}"[:11]
    c.text((80, 80), "State Bank of India", 38, True)
    c.text((1160, 90), "ACCOUNT STATEMENT", 28, True, anchor="ra")
    c.text((80, 160), f"Account Holder: {holder}", 22)
    c.text((80, 192), f"Account Number: {acct}", 22)
    c.text((760, 160), f"IFSC: {ifsc}", 22)
    start = date(2026, rng.randint(1, 10), 1)
    end = start + timedelta(days=29)
    c.text((760, 192), f"Period: {start.strftime('%d/%m/%Y')} to {end.strftime('%d/%m/%Y')}", 22)
    opening = round(rng.uniform(5000, 90000), 2)
    c.text((80, 240), f"Opening Balance: {opening:,.2f}", 22)
    y = 300
    c.line(y)
    cols = [80, 250, 650, 840, 1000]
    for x, h in zip(cols, ["Date", "Narration", "Debit", "Credit", "Balance"]):
        c.text((x, y + 12), h, 22, True)
    y += 50
    c.line(y)
    bal, tx, tcr, tdr = opening, [], 0.0, 0.0
    for i in range(rng.randint(5, 9)):
        dd = start + timedelta(days=3 * i + 1)
        if rng.random() < 0.4:
            amt, cr, dr = round(rng.uniform(1000, 40000), 2), None, None
            cr = amt
            bal += amt
            tcr += amt
            narr = rng.choice(["NEFT CR SALARY", "UPI CR FROM RAVI", "IMPS CR REFUND", "CASH DEPOSIT"])
        else:
            amt = round(rng.uniform(100, min(15000, bal - 100)), 2)
            dr, cr = amt, None
            bal -= amt
            tdr += amt
            narr = rng.choice(["UPI DR SWIGGY", "ATM WDL", "POS AMAZON", "ACH DR LIC PREMIUM", "NEFT DR RENT"])
        bal = round(bal, 2)
        y += 12
        vals = [dd.strftime("%d/%m/%Y"), narr, f"{dr:,.2f}" if dr else "", f"{cr:,.2f}" if cr else "",
                f"{bal:,.2f}"]
        for x, v in zip(cols, vals):
            c.text((x, y), v, 21)
        y += 32
        tx.append({"date": dd.isoformat(), "description": narr, "debit": dr, "credit": cr, "balance": bal})
    y += 20
    c.line(y)
    c.text((80, y + 25), f"Closing Balance: {bal:,.2f}", 24, True)
    truth = {"account_holder": holder, "account_number": acct, "ifsc": ifsc, "opening_balance": opening,
             "closing_balance": bal}
    return c.img, truth, {"transactions": tx}


def _resume(rng: random.Random) -> tuple[Any, dict, dict]:
    c = _Canvas()
    name = rng.choice(NAMES)
    email = name.lower().replace(" ", ".") + rng.choice(["@gmail.com", "@outlook.com", "@yahoo.in"])
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    skills = rng.sample(SKILLS, 6)
    comp = rng.choice(COMPANIES)
    title = rng.choice(["Data Analyst", "Software Engineer", "ML Engineer", "Business Analyst"])
    c.text((80, 80), name, 44, True)
    c.text((80, 140), f"{title} | Chennai, India", 22)
    c.text((80, 172), f"Email: {email}   Phone: {phone}", 22)
    c.text((80, 204), f"LinkedIn: linkedin.com/in/{name.lower().replace(' ', '-')}", 22)
    y = 260
    c.text((80, y), "SUMMARY", 26, True)
    c.text((80, y + 40), f"{title} with {rng.randint(2, 9)} years of experience building data products.", 22)
    y += 110
    c.text((80, y), "SKILLS", 26, True)
    c.text((80, y + 40), ", ".join(skills), 22)
    y += 110
    c.text((80, y), "EXPERIENCE", 26, True)
    c.text((80, y + 40), f"{title}, {comp}  (2021 - Present)", 22)
    c.text((80, y + 72), "- Built dashboards and automated monthly reporting.", 22)
    y += 140
    c.text((80, y), "EDUCATION", 26, True)
    c.text((80, y + 40), "B.E. Computer Science, Anna University (2019)", 22)
    truth = {"name": name, "email": email, "phone": "+91" + phone.replace("+91", "").replace(" ", ""),
             "skills": skills}
    return c.img, truth, {}


def scan_effect(img, rng: random.Random, strength: float = 1.0):
    """Make a clean page look photographed / scanned: tilt, blur, noise, JPEG."""
    import io

    import numpy as np
    from PIL import Image, ImageFilter

    img = img.rotate(rng.uniform(-2.5, 2.5) * strength, expand=True, fillcolor="white",
                     resample=Image.BICUBIC)
    scale = rng.uniform(0.55, 0.8)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9) * strength))
    arr = np.asarray(img).astype("float32")
    arr = arr * rng.uniform(0.85, 1.0) + rng.uniform(-10, 15)  # lighting
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9 * strength, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(rng.uniform(55, 80)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def make_samples(folder: str | Path, n: int = 8, scanned: bool = True, seed: int = 0,
                 kinds: tuple[str, ...] = ("invoice", "gst_invoice", "receipt", "bank_statement", "resume"),
                 formats: tuple[str, ...] = ("png", "jpg", "pdf")) -> list[dict]:
    """Write ``n`` sample documents (and ``truth.json``) to ``folder``.

    Returns ``[{"file", "template", "fields", "tables"}]`` with the correct values.
    """
    rng = random.Random(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        if kind in ("invoice", "gst_invoice"):
            img, truth, tables = _invoice(rng, layout=(i // len(kinds)) % 2, gst=kind == "gst_invoice")
        elif kind == "receipt":
            img, truth, tables = _receipt(rng)
        elif kind == "bank_statement":
            img, truth, tables = _statement(rng)
        else:
            img, truth, tables = _resume(rng)
        if scanned:
            img = scan_effect(img, rng)
        fmt = formats[i % len(formats)]
        path = folder / f"{i:02d}_{kind}.{fmt}"
        if fmt == "pdf":
            img.save(path, "PDF", resolution=150)
        else:
            img.save(path, quality=85) if fmt == "jpg" else img.save(path)
        out.append({"file": path.name, "template": kind, "fields": truth, "tables": tables})
    (folder / "truth.json").write_text(json.dumps(out, indent=2, default=str))
    return out
