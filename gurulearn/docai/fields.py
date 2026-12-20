"""
Field definitions and ready-made templates.

A field is a name plus (optionally) the labels it appears under on paper,
its type and a description for the LLM. Plain names work too: the library
knows the usual labels for ~80 common business fields and guesses the type
of anything else from its name ("due_date" is a date, "tax_amount" an amount).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Field:
    name: str
    type: str = "text"
    labels: list[str] = field(default_factory=list)
    description: str = ""
    required: bool = False
    position: str | None = None  # "top" for things like vendor names printed in the header
    pattern: str | None = None   # optional regex the value must match

    def __post_init__(self) -> None:
        if not self.labels:
            self.labels = [_humanize(self.name)]


def _humanize(name: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return re.sub(r"[_\-]+", " ", s).strip().lower()


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _humanize(name)).strip("_")


# name -> (type, labels, description, position)
KNOWN: dict[str, tuple[str, list[str], str, str | None]] = {
    # ---- invoices / bills
    "invoice_number": ("id", ["invoice no", "invoice number", "invoice #", "inv no", "invoice id",
                              "bill no", "bill number", "tax invoice no", "invoice num", "document no",
                              "ref no"], "The invoice / bill number", None),
    "invoice_date": ("date", ["invoice date", "date of invoice", "bill date", "dated", "date of issue",
                              "issue date", "date"], "Date the invoice was issued", None),
    "date": ("date", ["date", "invoice date", "bill date", "dated", "transaction date",
                      "date of issue", "issue date", "receipt date"], "The main date of the document", None),
    "due_date": ("date", ["due date", "payment due", "pay by", "due on", "payment due date", "due"],
                 "Date payment is due", None),
    "vendor": ("name", ["vendor", "seller", "supplier", "sold by", "billed by", "from", "company",
                        "merchant", "issued by", "service provider"],
               "Company that issued the document (seller / supplier / merchant)", "top"),
    "vendor_address": ("address", ["seller address", "vendor address", "supplier address", "address"],
                       "Address of the seller", None),
    "customer": ("name", ["bill to", "billed to", "customer", "buyer", "client", "sold to",
                          "customer name", "invoice to", "ship to", "consignee", "recipient"],
                 "Customer / buyer the document is addressed to", None),
    "customer_address": ("address", ["billing address", "customer address", "bill to address"],
                         "Address of the customer", None),
    "po_number": ("id", ["po number", "po no", "purchase order", "p.o. no", "order no", "order number",
                         "order id"], "Purchase order number", None),
    "subtotal": ("amount", ["subtotal", "sub total", "sub-total", "taxable value", "taxable amount",
                            "net amount", "amount before tax", "total before tax", "net total"],
                 "Total before tax", None),
    "tax": ("amount", ["tax", "total tax", "tax amount", "gst", "vat", "sales tax", "total gst",
                       "gst amount", "tax total"], "Total tax amount", None),
    "cgst": ("amount", ["cgst", "central tax", "cgst amount"], "CGST amount", None),
    "sgst": ("amount", ["sgst", "state tax", "utgst", "sgst amount"], "SGST / UTGST amount", None),
    "igst": ("amount", ["igst", "integrated tax", "igst amount"], "IGST amount", None),
    "discount": ("amount", ["discount", "less discount", "discount amount"], "Discount", None),
    "shipping": ("amount", ["shipping", "freight", "delivery charges", "shipping charges"],
                 "Shipping / freight charges", None),
    "total": ("amount", ["grand total", "total amount", "amount due", "total due", "invoice total",
                         "net payable", "amount payable", "total payable", "balance due", "total inr",
                         "total amount due", "total (inr)", "net amount payable", "total"],
              "Final total to be paid, including tax", None),
    "amount_in_words": ("text", ["amount in words", "rupees", "in words", "amount chargeable"],
                        "Total written in words", None),
    "currency": ("text", ["currency"], "Currency code such as INR, USD, EUR", None),
    "gstin": ("gstin", ["gstin", "gst no", "gst number", "gstin/uin", "gst in", "gst reg no"],
              "GSTIN of the seller (15 characters)", None),
    "vendor_gstin": ("gstin", ["supplier gstin", "seller gstin", "gstin", "our gstin", "gst no"],
                     "GSTIN of the seller", None),
    "customer_gstin": ("gstin", ["buyer gstin", "customer gstin", "recipient gstin", "gstin of buyer",
                                 "client gstin"], "GSTIN of the buyer", None),
    "pan": ("pan", ["pan", "pan no", "pan number", "permanent account number"], "PAN number", None),
    "place_of_supply": ("text", ["place of supply", "state of supply", "pos"], "Place of supply (state)", None),
    "hsn": ("id", ["hsn", "hsn code", "hsn/sac", "sac"], "HSN / SAC code", None),
    "payment_terms": ("text", ["payment terms", "terms", "terms of payment"], "Payment terms", None),
    "payment_method": ("text", ["payment method", "paid by", "payment mode", "mode of payment", "tender",
                                "card", "paid via"], "How it was paid (cash, card, UPI ...)", None),
    "bank_name": ("name", ["bank name", "bank"], "Name of the bank", "top"),
    "account_number": ("account_number", ["account number", "account no", "a/c no", "a/c number",
                                          "acc no", "account #", "ac no"], "Bank account number", None),
    "ifsc": ("ifsc", ["ifsc", "ifsc code", "ifs code"], "IFSC code", None),
    "upi_id": ("text", ["upi id", "upi", "vpa"], "UPI ID", None),
    # ---- receipts
    "merchant": ("name", ["merchant", "store", "shop", "restaurant", "outlet"], "Name of the shop / merchant",
                 "top"),
    "time": ("text", ["time"], "Time of the transaction", None),
    "receipt_number": ("id", ["receipt no", "receipt number", "receipt #", "bill no", "txn id",
                              "transaction id", "order no"], "Receipt number", None),
    # ---- bank statements
    "account_holder": ("name", ["account holder", "account name", "customer name", "name", "a/c name"],
                       "Name of the account holder", None),
    "statement_period": ("text", ["statement period", "period", "statement from", "from date",
                                  "statement for the period"], "Period the statement covers", None),
    "opening_balance": ("amount", ["opening balance", "balance brought forward", "previous balance",
                                   "balance b/f", "opening bal"], "Opening balance", None),
    "closing_balance": ("amount", ["closing balance", "balance carried forward", "ending balance",
                                   "balance c/f", "closing bal", "available balance"], "Closing balance", None),
    "total_credits": ("amount", ["total credits", "total deposits", "total cr", "credits total"], "Sum of credits", None),
    "total_debits": ("amount", ["total debits", "total withdrawals", "total dr", "debits total"], "Sum of debits", None),
    "branch": ("text", ["branch", "branch name"], "Bank branch", None),
    # ---- resumes / people
    "name": ("name", ["name", "full name", "candidate name", "applicant name"], "Person's full name", "top"),
    "email": ("email", ["email", "e-mail", "mail", "email id"], "Email address", None),
    "phone": ("phone", ["phone", "mobile", "mob", "tel", "telephone", "contact", "contact no",
                        "phone no", "cell"], "Phone number", None),
    "address": ("address", ["address", "residential address", "permanent address"], "Postal address", None),
    "linkedin": ("url", ["linkedin"], "LinkedIn profile URL", None),
    "github": ("url", ["github"], "GitHub profile URL", None),
    "skills": ("list", ["skills", "technical skills", "key skills", "core competencies", "technologies",
                        "skill set", "expertise"], "List of skills", None),
    "experience": ("section", ["experience", "work experience", "professional experience",
                               "employment history", "work history", "career history"],
                   "Work experience section", None),
    "education": ("section", ["education", "academic qualifications", "qualifications",
                              "educational qualifications", "academics"], "Education section", None),
    "total_experience": ("text", ["total experience", "experience", "years of experience"],
                         "Total years of work experience", None),
    "current_company": ("text", ["current company", "current employer", "present employer", "company"],
                        "Most recent employer", None),
    "current_title": ("text", ["designation", "current role", "title", "position", "role"],
                      "Most recent job title", None),
    "summary": ("section", ["summary", "profile", "objective", "about me", "professional summary",
                            "career objective"], "Profile summary", None),
    "certifications": ("list", ["certifications", "certificates", "licenses"], "Certifications", None),
    "languages": ("list", ["languages", "languages known"], "Languages known", None),
    "date_of_birth": ("date", ["date of birth", "dob", "d.o.b", "birth date", "born"], "Date of birth", None),
    "gender": ("text", ["gender", "sex"], "Gender", None),
    "nationality": ("text", ["nationality"], "Nationality", None),
    "father_name": ("name", ["father's name", "father name", "s/o", "son of", "d/o"], "Father's name", None),
    "id_number": ("id", ["id no", "id number", "card no", "document number", "aadhaar no", "aadhaar",
                         "licence no", "license no", "passport no", "dl no"], "ID / card number", None),
    "aadhaar": ("id", ["aadhaar", "aadhaar no", "aadhaar number", "uid"], "Aadhaar number", None),
    "passport_number": ("id", ["passport no", "passport number"], "Passport number", None),
    "expiry_date": ("date", ["expiry date", "date of expiry", "valid till", "valid upto", "valid until",
                             "expires", "exp"], "Expiry date", None),
    "issue_date": ("date", ["issue date", "date of issue", "issued on"], "Issue date", None),
    # ---- generic forms / claims / POs
    "policy_number": ("id", ["policy no", "policy number"], "Insurance policy number", None),
    "claim_number": ("id", ["claim no", "claim number", "claim id"], "Claim number", None),
    "patient_name": ("name", ["patient name", "patient", "name of patient"], "Patient name", None),
    "doctor": ("name", ["doctor", "consultant", "dr", "physician", "treating doctor"], "Doctor", None),
    "hospital": ("name", ["hospital", "clinic", "hospital name"], "Hospital", "top"),
    "diagnosis": ("text", ["diagnosis", "provisional diagnosis", "final diagnosis"], "Diagnosis", None),
    "admission_date": ("date", ["date of admission", "admission date", "doa"], "Admission date", None),
    "discharge_date": ("date", ["date of discharge", "discharge date", "dod"], "Discharge date", None),
    "delivery_date": ("date", ["delivery date", "expected delivery", "ship date"], "Delivery date", None),
    "quantity": ("number", ["quantity", "qty"], "Quantity", None),
    "unit_price": ("amount", ["unit price", "rate", "price"], "Unit price", None),
}

ALIASES = {
    "invoice_no": "invoice_number", "invoice_num": "invoice_number", "inv_no": "invoice_number",
    "bill_no": "invoice_number", "invoice_id": "invoice_number", "number": "invoice_number",
    "grand_total": "total", "total_amount": "total", "amount": "total", "amount_due": "total",
    "net_payable": "total", "seller": "vendor", "supplier": "vendor", "company": "vendor",
    "vendor_name": "vendor", "company_name": "vendor", "store": "merchant", "shop": "merchant",
    "buyer": "customer", "client": "customer", "bill_to": "customer", "customer_name": "customer",
    "gst": "tax", "vat": "tax", "tax_amount": "tax", "total_tax": "tax", "gst_amount": "tax",
    "gst_number": "gstin", "gst_no": "gstin", "seller_gstin": "vendor_gstin", "supplier_gstin": "vendor_gstin",
    "buyer_gstin": "customer_gstin", "mobile": "phone", "phone_number": "phone", "contact": "phone",
    "email_address": "email", "e_mail": "email", "dob": "date_of_birth", "birth_date": "date_of_birth",
    "full_name": "name", "candidate_name": "name", "ifsc_code": "ifsc", "account_no": "account_number",
    "acc_no": "account_number", "a_c_no": "account_number", "holder": "account_holder",
    "period": "statement_period", "purchase_order": "po_number", "order_number": "po_number",
    "years_of_experience": "total_experience", "skill": "skills", "receipt_no": "receipt_number",
    "pan_number": "pan", "pan_no": "pan", "aadhaar_number": "aadhaar", "aadhar": "aadhaar",
}

_TYPE_HINTS = [
    (r"(^|_)(tax|gst|vat|interest|discount|commission)_rate(_|$)|(^|_)(percent|percentage|pct)(_|$)",
     "percent"),
    (r"(^|_)(date|dob|dated|day|deadline|expiry|valid)(_|$)", "date"),
    (r"(^|_)(total|amount|amt|price|cost|tax|gst|vat|fee|fees|charge|charges|balance|salary|"
     r"subtotal|discount|paid|due|premium|value|mrp|rate)(_|$)", "amount"),
    (r"(^|_)(qty|quantity|count|units|pieces|age)(_|$)", "number"),
    (r"(^|_)(percent|percentage|pct)(_|$)", "percent"),
    (r"(^|_)(email|mail)(_|$)", "email"),
    (r"(^|_)(phone|mobile|tel|telephone|contact|fax)(_|$)", "phone"),
    (r"(^|_)gstin(_|$)", "gstin"),
    (r"(^|_)pan(_|$)", "pan"),
    (r"(^|_)ifsc(_|$)", "ifsc"),
    (r"(^|_)(url|website|link|linkedin|github)(_|$)", "url"),
    (r"(^|_)(no|number|num|id|code|ref|reference)(_|$)", "id"),
    (r"(^|_)(address)(_|$)", "address"),
    (r"(^|_)(name|vendor|customer|merchant|person|holder)(_|$)", "name"),
]


PATTERNS = {
    "total_experience": r"\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)(?:\s+\d+\s*months?)?",
    "time": r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?",
    "place_of_supply": None,
}


def make_field(spec: Any) -> Field:
    """Turn a name, (name, description) pair, dict or Field into a :class:`Field`."""
    if isinstance(spec, Field):
        return spec
    description = ""
    extra: dict[str, Any] = {}
    if isinstance(spec, dict):
        extra = dict(spec)
        name = extra.pop("name")
        description = extra.pop("description", "")
    elif isinstance(spec, (tuple, list)):
        name, description = spec[0], spec[1] if len(spec) > 1 else ""
    else:
        name = str(spec)
    key = _key(name)
    canon = ALIASES.get(key, key)
    if canon in KNOWN:
        type_, labels, desc, pos = KNOWN[canon]
        labels = list(dict.fromkeys([_humanize(name)] + labels)) if canon != key else list(labels)
        f = Field(name=name, type=type_, labels=labels, description=description or desc, position=pos,
                  pattern=PATTERNS.get(canon))
    else:
        type_ = "text"
        for rx, t in _TYPE_HINTS:
            if re.search(rx, key):
                type_ = t
                break
        f = Field(name=name, type=type_, labels=[_humanize(name)], description=description)
    for k, v in extra.items():
        if k == "labels" and isinstance(v, str):
            v = [v]
        if k == "labels":
            v = list(dict.fromkeys([x.lower() for x in v] + f.labels))
        setattr(f, k, v)
    return f


# --------------------------------------------------------------------------- templates

TEMPLATES: dict[str, dict[str, Any]] = {
    "invoice": {
        "fields": ["vendor", "invoice_number", "invoice_date", "due_date", "customer", "po_number",
                   "subtotal", "tax", "total", "currency", "vendor_gstin", "payment_terms"],
        "required": ["vendor", "invoice_number", "invoice_date", "total"],
        "tables": "line_items",
        "keywords": ["invoice", "bill to", "invoice no", "due date", "subtotal", "amount due"],
    },
    "gst_invoice": {
        "fields": ["vendor", "vendor_gstin", "customer", "customer_gstin", "invoice_number",
                   "invoice_date", "due_date", "place_of_supply", "subtotal", "cgst", "sgst", "igst", "tax",
                   "total", "amount_in_words", "currency"],
        "required": ["vendor", "vendor_gstin", "invoice_number", "invoice_date", "total"],
        "tables": "line_items",
        "keywords": ["gstin", "tax invoice", "cgst", "sgst", "igst", "hsn", "place of supply"],
    },
    "receipt": {
        "fields": ["merchant", "date", "time", "receipt_number", "subtotal", "tax", "total",
                   "payment_method", "currency"],
        "required": ["merchant", "date", "total"],
        "tables": "line_items",
        "keywords": ["receipt", "thank you", "cashier", "change", "cash", "visit again", "tender"],
    },
    "bank_statement": {
        "fields": ["bank_name", "account_holder", "account_number", "ifsc", "branch",
                   "statement_period", "opening_balance", "closing_balance", "total_credits",
                   "total_debits", "currency"],
        "required": ["account_number", "closing_balance"],
        "tables": "transactions",
        "keywords": ["statement", "opening balance", "closing balance", "withdrawal", "deposit",
                     "debit", "credit", "narration", "ifsc", "account statement"],
    },
    "resume": {
        "fields": ["name", "email", "phone", "linkedin", "github", "address", "summary", "skills",
                   "experience", "education", "total_experience", "current_company", "current_title",
                   "certifications", "languages"],
        "required": ["name", "email"],
        "tables": None,
        "keywords": ["experience", "education", "skills", "resume", "curriculum vitae", "projects",
                     "objective", "linkedin"],
    },
    "purchase_order": {
        "fields": ["vendor", "customer", "po_number", "date", "delivery_date", "subtotal", "tax",
                   "total", "payment_terms", "currency"],
        "required": ["po_number", "date", "total"],
        "tables": "line_items",
        "keywords": ["purchase order", "po number", "po no", "delivery date", "ship to"],
    },
    "id_card": {
        "fields": ["name", "id_number", "date_of_birth", "gender", "father_name", "address",
                   "issue_date", "expiry_date", "nationality"],
        "required": ["name", "id_number"],
        "tables": None,
        "keywords": ["date of birth", "dob", "government of", "identity", "licence", "passport",
                     "aadhaar", "card", "valid till"],
    },
    "medical_bill": {
        "fields": ["hospital", "patient_name", "doctor", "admission_date", "discharge_date",
                   "invoice_number", "diagnosis", "total", "policy_number", "claim_number"],
        "required": ["hospital", "patient_name", "total"],
        "tables": "line_items",
        "keywords": ["patient", "hospital", "admission", "discharge", "diagnosis", "ward", "doctor"],
    },
}


def template_fields(name: str) -> list[Field]:
    if name not in TEMPLATES:
        raise ValueError(f"Unknown template {name!r}. Choose from: {', '.join(TEMPLATES)}")
    t = TEMPLATES[name]
    fields = [make_field(f) for f in t["fields"]]
    for f in fields:
        f.required = f.name in t.get("required", [])
    return fields


def detect_template(text: str) -> tuple[str | None, float]:
    """Guess the document kind from its words. Returns (template, score 0-1)."""
    t = text.lower()
    scores = {}
    for name, spec in TEMPLATES.items():
        hits = sum(1 for k in spec["keywords"] if k in t)
        scores[name] = hits / len(spec["keywords"])
    # a GST invoice is also an invoice: prefer the more specific one when it has real evidence
    if scores.get("gst_invoice", 0) >= 0.4 and re.search(r"\bgstin\b", t):
        scores["gst_invoice"] += 0.5
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] >= 0.25 else (None, scores[best])
