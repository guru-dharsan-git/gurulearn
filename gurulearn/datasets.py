"""
Ready-to-use sample datasets for many fields, so anyone can try gurulearn
in a minute without hunting for data.

    >>> from gurulearn import datasets
    >>> datasets.list_datasets()                    # what is available
    >>> df = datasets.load("loan_default")
    >>> df.attrs["target"], df.attrs["task"]
    ('defaulted', 'classification')

Most sets are synthetic but realistic (generated with a fixed seed, so they
are identical everywhere and need no download). ``breast_cancer``,
``diabetes_progression`` and ``wine`` are real datasets bundled with
scikit-learn.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

_REGISTRY: dict[str, dict] = {}


def _register(name: str, field: str, task: str, target: str | None, description: str,
              extra: dict | None = None):
    def deco(fn: Callable[[int, np.random.RandomState], pd.DataFrame]):
        _REGISTRY[name] = dict(fn=fn, field=field, task=task, target=target,
                               description=description, extra=extra or {})
        return fn
    return deco


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --------------------------------------------------------------------------- health
@_register("heart_disease", "healthcare", "classification", "heart_disease",
           "Patient vitals and history; predict heart disease (yes/no).")
def _heart(n, rng):
    age = rng.randint(29, 80, n)
    sex = rng.choice(["female", "male"], n)
    bp = (rng.normal(128, 17, n) + (age - 50) * 0.4).round()
    chol = rng.normal(240, 45, n).round()
    smoker = rng.choice(["no", "yes"], n, p=[0.7, 0.3])
    diabetic = rng.choice(["no", "yes"], n, p=[0.85, 0.15])
    max_hr = (220 - age - rng.normal(15, 12, n)).round()
    chest_pain = rng.choice(["none", "atypical", "typical"], n, p=[0.5, 0.3, 0.2])
    z = (0.06 * (age - 55) + 0.8 * (sex == "male") + 0.02 * (bp - 130) + 0.006 * (chol - 240)
         + 0.9 * (smoker == "yes") + 0.8 * (diabetic == "yes") - 0.03 * (max_hr - 150)
         + 1.4 * (chest_pain == "typical") + 0.5 * (chest_pain == "atypical") - 0.6)
    y = np.where(rng.rand(n) < _sigmoid(z), "yes", "no")
    return pd.DataFrame(dict(age=age, sex=sex, resting_bp=bp, cholesterol=chol, smoker=smoker,
                             diabetic=diabetic, max_heart_rate=max_hr, chest_pain=chest_pain,
                             heart_disease=y))


@_register("hospital_admissions", "healthcare", "forecast", "admissions",
           "Daily admissions for three hospital wards over two years.",
           {"date": "date", "id_column": "ward"})
def _admissions(n, rng):
    days = pd.date_range("2023-01-01", periods=730, freq="D")
    rows = []
    for ward, base in [("emergency", 120), ("pediatrics", 35), ("cardiology", 22)]:
        t = np.arange(len(days))
        weekly = np.where(days.day_of_week >= 5, -0.12, 0.04)
        yearly = 0.15 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365)  # winter peak
        lam = base * (1 + weekly + yearly + 0.0002 * t)
        rows.append(pd.DataFrame({"date": days, "ward": ward, "admissions": rng.poisson(lam)}))
    return pd.concat(rows, ignore_index=True)


@_register("clinical_notes", "healthcare", "text", "department",
           "Short triage notes; route each note to a department.")
def _notes(n, rng):
    vocab = {
        "cardiology": ["chest pain radiating to left arm", "palpitations and shortness of breath",
                       "high blood pressure and dizziness", "irregular heartbeat noticed"],
        "orthopedics": ["fell and twisted ankle", "knee pain after running", "lower back pain lifting boxes",
                        "swollen wrist after fall"],
        "dermatology": ["itchy red rash on arms", "mole changed colour", "acne flare on face",
                        "dry flaking skin patches"],
        "neurology": ["severe migraine with aura", "numbness in left hand", "recurring headaches and blurred vision",
                      "tremor in right hand"],
    }
    labels = rng.choice(list(vocab), n)
    extra = ["for two days", "since last week", "getting worse", "mild", "patient anxious",
             "no prior history", "worse at night", "after exercise"]
    text = [f"{rng.choice(vocab[l])}, {rng.choice(extra)}" for l in labels]
    return pd.DataFrame({"note": text, "department": labels})


# --------------------------------------------------------------------------- finance
@_register("loan_default", "finance", "classification", "defaulted",
           "Loan applications; predict who defaults (imbalanced: ~12% yes).")
def _loans(n, rng):
    income = rng.lognormal(10.8, 0.5, n).round(-2)
    amount = (income * rng.uniform(0.1, 0.8, n)).round(-2)
    credit = rng.normal(680, 70, n).clip(300, 850).round()
    years_employed = rng.exponential(5, n).round(1)
    purpose = rng.choice(["home", "car", "education", "business", "personal"], n)
    term = rng.choice([12, 36, 60], n)
    late = rng.poisson(0.6, n)
    z = (-2.6 + 2.2 * amount / income - 0.012 * (credit - 680) - 0.08 * years_employed
         + 0.5 * late + 0.4 * (purpose == "business") + 0.01 * (term - 36))
    y = np.where(rng.rand(n) < _sigmoid(z), "yes", "no")
    return pd.DataFrame(dict(annual_income=income, loan_amount=amount, credit_score=credit,
                             years_employed=years_employed, purpose=purpose, term_months=term,
                             late_payments=late, defaulted=y))


@_register("card_transactions", "finance", "anomaly", "is_fraud",
           "Card transactions with ~1% fraud (use AnomalyDetector or MLModelAnalysis).")
def _fraud(n, rng):
    amount = rng.lognormal(3.5, 0.9, n).round(2)
    hour = rng.choice(24, n, p=np.r_[np.full(6, 0.01), np.full(18, 0.94 / 18)])
    merchant = rng.choice(["grocery", "fuel", "online", "restaurant", "travel", "electronics"], n)
    distance = rng.exponential(8, n).round(1)
    fraud = rng.rand(n) < 0.01
    amount[fraud] = (amount[fraud] * rng.uniform(5, 30, fraud.sum())).round(2)
    hour[fraud] = rng.choice([0, 1, 2, 3, 4], fraud.sum())
    far = fraud & (rng.rand(n) < 0.8)  # most, but not all, frauds happen far from home
    distance[far] = rng.uniform(40, 3000, far.sum()).round(1)
    merchant[fraud] = rng.choice(["online", "electronics", "travel"], fraud.sum())
    return pd.DataFrame(dict(amount=amount, hour=hour, merchant=merchant,
                             km_from_home=distance, is_fraud=fraud.astype(int)))


@_register("house_prices", "real_estate", "regression", "price",
           "Homes with size, rooms, location and age; predict the sale price.")
def _houses(n, rng):
    area = rng.normal(1500, 450, n).clip(400).round()
    bedrooms = np.clip((area / 500 + rng.normal(0, 0.7, n)).round(), 1, 7).astype(int)
    location = rng.choice(["city_center", "suburb", "rural"], n, p=[0.3, 0.5, 0.2])
    age = rng.randint(0, 60, n)
    parking = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    loc = np.select([location == "city_center", location == "suburb"], [2.0, 1.3], 1.0)
    price = (area * 120 * loc + bedrooms * 8000 - age * 900 + (parking == "yes") * 12000
             + rng.normal(0, 15000, n)).round(-2)
    return pd.DataFrame(dict(area_sqft=area, bedrooms=bedrooms, location=location,
                             age_years=age, parking=parking, price=price))


# --------------------------------------------------------------------------- education
@_register("student_performance", "education", "regression", "final_score",
           "Students' study habits and background; predict the final exam score (0-100).")
def _students(n, rng):
    hours = rng.gamma(3, 2, n).round(1)
    attendance = rng.beta(8, 2, n).round(2) * 100
    prev = rng.normal(65, 12, n).clip(20, 100).round()
    sleep = rng.normal(7, 1.1, n).clip(4, 10).round(1)
    tutoring = rng.choice(["yes", "no"], n, p=[0.3, 0.7])
    internet = rng.choice(["yes", "no"], n, p=[0.8, 0.2])
    score = (20 + 2.2 * hours + 0.25 * attendance + 0.35 * prev + 1.5 * (sleep - 7)
             + 4 * (tutoring == "yes") + 2 * (internet == "yes") + rng.normal(0, 5, n))
    return pd.DataFrame(dict(study_hours_week=hours, attendance_pct=attendance,
                             previous_score=prev, sleep_hours=sleep, tutoring=tutoring,
                             internet_access=internet, final_score=score.clip(0, 100).round(1)))


# --------------------------------------------------------------------------- retail / business
@_register("retail_sales", "retail", "forecast", "units_sold",
           "Daily units sold for four stores over two years (weekly + yearly seasonality).",
           {"date": "date", "id_column": "store"})
def _retail(n, rng):
    days = pd.date_range("2023-01-01", periods=730, freq="D")
    t = np.arange(len(days))
    rows = []
    for store, base in [("chennai", 220), ("mumbai", 310), ("delhi", 280), ("online", 450)]:
        weekly = np.where(days.day_of_week >= 5, 0.25, 0.0)
        festive = 0.35 * np.exp(-((days.day_of_year - 300) ** 2) / (2 * 12 ** 2))  # Diwali-like peak
        trend = 0.0005 * t
        lam = base * (1 + weekly + festive + trend + 0.05 * np.sin(2 * np.pi * t / 365))
        rows.append(pd.DataFrame({"date": days, "store": store, "units_sold": rng.poisson(lam)}))
    return pd.concat(rows, ignore_index=True)


@_register("customer_churn", "business", "classification", "churned",
           "Subscription customers; predict who cancels (churns).")
def _churn(n, rng):
    tenure = rng.randint(1, 72, n)
    monthly = rng.normal(65, 25, n).clip(15).round(2)
    contract = rng.choice(["monthly", "one_year", "two_year"], n, p=[0.55, 0.25, 0.2])
    tickets = rng.poisson(1.2, n)
    payment = rng.choice(["card", "upi", "bank_transfer", "cash"], n)
    z = (0.6 - 0.04 * tenure + 0.015 * (monthly - 65) + 1.2 * (contract == "monthly")
         - 0.8 * (contract == "two_year") + 0.35 * tickets + 0.3 * (payment == "cash"))
    y = np.where(rng.rand(n) < _sigmoid(z), "yes", "no")
    return pd.DataFrame(dict(tenure_months=tenure, monthly_charges=monthly, contract=contract,
                             support_tickets=tickets, payment_method=payment, churned=y))


@_register("support_tickets", "customer_service", "text", "category",
           "Customer messages; route each to billing, technical, delivery or account.")
def _tickets(n, rng):
    vocab = {
        "billing": ["I was charged twice this month", "refund has not arrived yet",
                    "invoice amount is wrong", "cancel my subscription and refund"],
        "technical": ["app crashes when I open it", "cannot connect to wifi after update",
                      "error 500 on the checkout page", "the screen freezes on login"],
        "delivery": ["my order has not arrived", "package delivered to wrong address",
                     "tracking shows no update for a week", "item arrived damaged"],
        "account": ["forgot my password", "how do I change my email",
                    "account locked after too many attempts", "delete my account please"],
    }
    labels = rng.choice(list(vocab), n)
    tail = ["please help", "this is urgent", "thanks", "very frustrating", "", "asap"]
    text = [f"{rng.choice(vocab[l])} {rng.choice(tail)}".strip() for l in labels]
    return pd.DataFrame({"message": text, "category": labels})


@_register("product_reviews", "retail", "text", "sentiment",
           "Product reviews labelled positive / negative.")
def _reviews(n, rng):
    pos = ["absolutely love it", "great value for money", "works exactly as described",
           "fast delivery and good packaging", "excellent build quality", "would buy again"]
    neg = ["stopped working after a week", "complete waste of money", "cheap material and flimsy",
           "not as described at all", "terrible customer support", "arrived broken"]
    labels = rng.choice(["positive", "negative"], n)
    prod = ["phone", "blender", "shoes", "headphones", "backpack", "lamp"]
    text = [f"The {rng.choice(prod)}: {rng.choice(pos if l == 'positive' else neg)}." for l in labels]
    return pd.DataFrame({"review": text, "sentiment": labels})


# --------------------------------------------------------------------------- agriculture / industry / energy
@_register("crop_yield", "agriculture", "regression", "yield_tonnes_per_ha",
           "Field conditions; predict crop yield (tonnes per hectare).")
def _crops(n, rng):
    crop = rng.choice(["rice", "wheat", "maize", "millet"], n)
    rain = rng.normal(900, 250, n).clip(200).round()
    temp = rng.normal(26, 4, n).round(1)
    fert = rng.uniform(50, 250, n).round()
    soil = rng.choice(["clay", "loam", "sandy"], n)
    irrigated = rng.choice(["yes", "no"], n)
    base = pd.Series(crop).map({"rice": 4.0, "wheat": 3.4, "maize": 5.0, "millet": 1.8}).to_numpy()
    y = (base + 0.0012 * (rain - 900) - 0.05 * (temp - 26) ** 2 / 4 + 0.006 * (fert - 150)
         + 0.4 * (soil == "loam") - 0.3 * (soil == "sandy") + 0.6 * (irrigated == "yes")
         + rng.normal(0, 0.35, n))
    return pd.DataFrame(dict(crop=crop, rainfall_mm=rain, avg_temp_c=temp, fertilizer_kg_ha=fert,
                             soil=soil, irrigated=irrigated, yield_tonnes_per_ha=y.clip(0.2).round(2)))


@_register("machine_sensors", "manufacturing", "anomaly", "failure",
           "Sensor readings from machines; spot readings that signal a failure.")
def _sensors(n, rng):
    temp = rng.normal(70, 4, n)
    vib = rng.normal(0.3, 0.05, n)
    pressure = rng.normal(100, 6, n)
    rpm = rng.normal(1500, 60, n)
    fail = rng.rand(n) < 0.02
    temp[fail] += rng.uniform(12, 25, fail.sum())
    vib[fail] *= rng.uniform(2, 4, fail.sum())
    machine = rng.choice(["press_1", "press_2", "lathe_1", "lathe_2"], n)
    return pd.DataFrame(dict(machine=machine, temperature_c=temp.round(2), vibration_g=vib.round(3),
                             pressure_kpa=pressure.round(1), rpm=rpm.round(), failure=fail.astype(int)))


@_register("energy_load", "energy", "forecast", "load_mw",
           "Hourly electricity demand for eight weeks.", {"date": "timestamp"})
def _energy(n, rng):
    ts = pd.date_range("2024-06-01", periods=24 * 56, freq="h")
    h = ts.hour.to_numpy()
    daily = 0.25 * np.sin(2 * np.pi * (h - 9) / 24) + 0.15 * np.exp(-((h - 20) ** 2) / 6)
    weekly = np.where(ts.day_of_week >= 5, -0.1, 0.0)
    load = 800 * (1 + daily + weekly) + rng.normal(0, 20, len(ts))
    return pd.DataFrame({"timestamp": ts, "load_mw": load.round(1)})


# --------------------------------------------------------------------------- real (scikit-learn)
@_register("breast_cancer", "healthcare", "classification", "diagnosis",
           "Real: tumour measurements from the Wisconsin study (scikit-learn).")
def _bc(n, rng):
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer(as_frame=True)
    df = d.frame.rename(columns={"target": "diagnosis"})
    df["diagnosis"] = df["diagnosis"].map({0: "malignant", 1: "benign"})
    return df


@_register("diabetes_progression", "healthcare", "regression", "progression",
           "Real: disease progression one year after baseline (scikit-learn).")
def _diab(n, rng):
    from sklearn.datasets import load_diabetes

    return load_diabetes(as_frame=True).frame.rename(columns={"target": "progression"})


@_register("wine", "research", "classification", "cultivar",
           "Real: chemical analysis of wines from three cultivars (scikit-learn).")
def _wine(n, rng):
    from sklearn.datasets import load_wine

    df = load_wine(as_frame=True).frame.rename(columns={"target": "cultivar"})
    df["cultivar"] = "cultivar_" + df["cultivar"].astype(str)
    return df


# --------------------------------------------------------------------------- API
def list_datasets(field: str | None = None) -> pd.DataFrame:
    """Table of available datasets (optionally only for one field)."""
    rows = [{"name": k, "field": v["field"], "task": v["task"], "target": v["target"],
             "description": v["description"]} for k, v in _REGISTRY.items()]
    df = pd.DataFrame(rows)
    if field:
        df = df[df["field"] == field]
    return df.reset_index(drop=True)


def load(name: str, n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Load a sample dataset by name.

    ``df.attrs`` holds ``target``, ``task``, ``field`` and, for forecasting
    sets, ``date`` / ``id_column``, so you can pass them straight on::

        df = datasets.load("retail_sales")
        gl.Forecaster(horizon=14).fit(df, target=df.attrs["target"],
                                      id_column=df.attrs["id_column"])
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(_REGISTRY)}")
    info = _REGISTRY[name]
    df = info["fn"](int(n), np.random.RandomState(seed))
    df.attrs.update({"name": name, "target": info["target"], "task": info["task"],
                     "field": info["field"], "description": info["description"], **info["extra"]})
    return df


__all__ = ["list_datasets", "load"]
