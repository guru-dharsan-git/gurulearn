"""Tests for the 6.1 additions: unified API, new models, data, reports and apps."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

import gurulearn as gl
from gurulearn import datasets


# ---------------------------------------------------------------- data
def test_read_many_formats(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    df.to_csv(tmp_path / "semi.csv", sep=";", index=False)
    assert gl.read(tmp_path / "semi.csv").shape == (3, 2)
    df.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    assert list(gl.read(tmp_path / "t.tsv").columns) == ["a", "b"]
    df.to_json(tmp_path / "r.jsonl", orient="records", lines=True)
    assert len(gl.read(tmp_path / "r.jsonl")) == 3
    (tmp_path / "n.json").write_text(json.dumps([{"a": 1, "b": {"c": 2}}]))
    assert len(gl.read(tmp_path / "n.json")) == 1
    with sqlite3.connect(tmp_path / "db.sqlite") as conn:
        df.to_sql("t", conn, index=False)
    assert len(gl.read(f"sqlite:///{tmp_path / 'db.sqlite'}", table="t")) == 3
    assert gl.read([{"a": 1}]).shape == (1, 1)
    pytest.importorskip("openpyxl")
    df.to_excel(tmp_path / "x.xlsx", index=False)
    assert gl.read(tmp_path / "x.xlsx").shape == (3, 2)


def test_load_documents_and_chunks(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\n" + "Sentence number one. " * 200)
    (tmp_path / "b.html").write_text("<p>Hello <b>world</b></p><script>bad()</script>")
    recs = gl.load_documents(tmp_path, chunk_size=300, overlap=50)
    assert any("Hello world" in r["text"] for r in recs)
    assert all("bad()" not in r["text"] for r in recs)
    assert sum(r["source"].endswith("a.md") for r in recs) > 5
    assert all(len(r["text"]) <= 300 for r in recs)


def test_datasets_all_load():
    table = datasets.list_datasets()
    assert len(table) >= 15 and {"healthcare", "finance", "education"} <= set(table["field"])
    for name in table["name"]:
        df = datasets.load(name, n=120)
        assert len(df) > 0
        target = df.attrs["target"]
        assert target is None or target in df.columns
    assert datasets.load("loan_default", n=50).equals(datasets.load("loan_default", n=50))


# ---------------------------------------------------------------- tabular
@pytest.fixture
def patients():
    return datasets.load("heart_disease", n=300)


def test_tabular_unified_api(tmp_path, patients):
    m = gl.MLModelAnalysis(metric="recall", class_weight="balanced",
                           models=["logistic_regression", "random_forest"], verbose=False)
    assert m.fit(patients, target="heart_disease") is m
    ev = m.evaluate()
    assert {"accuracy", "recall", "f1"} <= set(ev)
    assert "test_recall" in m.result.metrics.to_dict()
    proba = m.predict_proba(patients.head(4))
    assert list(proba.columns) == ["no", "yes"] and np.allclose(proba.sum(axis=1), 1)
    assert m.evaluate(patients.head(60))["n_samples"] == 60
    imp = m.explain(method="permutation")
    assert set(imp["feature"]) <= set(patients.columns)
    path = m.save(tmp_path / "m.joblib")
    loaded = gl.load(path)
    assert isinstance(loaded, gl.MLModelAnalysis)
    assert list(loaded.predict(patients.head(3))) == list(m.predict(patients.head(3)))
    assert type(gl.MLModelAnalysis.load(path)).__name__ == "MLModelAnalysis"


def test_tabular_custom_estimator_and_metric_function():
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error

    df = datasets.load("house_prices", n=200)
    m = gl.MLModelAnalysis(models={"ridge": Ridge()}, verbose=False).fit(df, target="price")
    assert m.result.model_name == "ridge"
    m2 = gl.MLModelAnalysis(metric=lambda y, p: -mean_absolute_error(y, p),
                            models=["linear_regression", "decision_tree"], verbose=False)
    m2.fit(df, target="price")
    assert set(m2.model_scores) == {"linear_regression", "decision_tree"}
    assert m2.evaluate()["mae"] > 0


def test_tabular_free_text_column():
    rng = np.random.RandomState(0)
    notes = ["patient reports crushing chest pain and sweating",
             "routine follow up visit everything looks normal"]
    lab = rng.randint(0, 2, 200)
    df = pd.DataFrame({"note": [f"{notes[i]} visit {k}" for k, i in enumerate(lab)],
                       "age": rng.randint(20, 80, 200), "y": np.where(lab == 0, "cardiac", "ok")})
    m = gl.MLModelAnalysis(models=["logistic_regression"], verbose=False).fit(df, target="y")
    assert m._text_columns == ["note"]
    assert m.evaluate()["accuracy"] > 0.95
    assert any(f.startswith("note:") for f in m.feature_names)


def test_old_api_still_works(tmp_path, patients):
    m = gl.MLModelAnalysis(models=["logistic_regression"])
    res = m.train_and_evaluate(patients, "heart_disease", save_path=tmp_path / "old.joblib")
    assert res.metrics.test_accuracy is not None
    m2 = gl.MLModelAnalysis().load_model(tmp_path / "old.joblib")
    assert len(m2.predict(patients.head(2))) == 2
    m3 = gl.MLModelAnalysis()
    assert m3.load(tmp_path / "old.joblib") is m3  # instance call keeps old behaviour


# ---------------------------------------------------------------- text
def test_text_classifier(tmp_path):
    df = datasets.load("support_tickets", n=300)
    clf = gl.TextClassifier(verbose=False).fit(df, target="category", text="message")
    assert clf.evaluate()["accuracy"] > 0.9
    assert clf.predict("I forgot my password")[0] == "account"
    assert clf.predict_proba(["refund please"]).shape == (1, 4)
    assert not clf.top_words(3).empty
    clf.save(tmp_path / "t.joblib")
    again = gl.load(tmp_path / "t.joblib")
    assert list(again.predict(["app crashes"])) == list(clf.predict(["app crashes"]))
    lists = gl.TextClassifier(models="linear_svm", verbose=False).fit(
        ["good"] * 6 + ["bad"] * 6, labels=["p"] * 6 + ["n"] * 6)
    assert lists.predict_proba(["good", "bad"]).shape == (2, 2)


# ---------------------------------------------------------------- forecast
def test_forecaster_multi_series(tmp_path):
    df = datasets.load("retail_sales")
    df = df[df["date"] < "2023-09-01"]
    fc = gl.Forecaster(horizon=7, verbose=False).fit(df, target="units_sold", id_column="store")
    out = fc.predict()
    assert len(out) == 7 * 4
    assert (out["lower_95"] <= out["forecast"]).all() and (out["forecast"] <= out["upper_95"]).all()
    assert out["date"].min() == pd.Timestamp("2023-09-01")
    assert fc.metrics["backtest_mape"] < 30
    fc.save(tmp_path / "f.joblib")
    assert gl.load(tmp_path / "f.joblib").predict(horizon=3, series="online").shape[0] == 3


def test_forecaster_monthly_and_series_input():
    idx = pd.date_range("2020-01-01", periods=48, freq="MS")
    s = pd.Series(100 + 10 * np.sin(np.arange(48) / 12 * 2 * np.pi) + np.arange(48), index=idx)
    fc = gl.Forecaster(horizon=6, verbose=False).fit(s)
    assert fc._m == 12
    assert len(fc.predict()) == 6


# ---------------------------------------------------------------- anomaly
def test_anomaly_detector(tmp_path):
    df = datasets.load("card_transactions", n=3000)
    det = gl.AnomalyDetector(contamination=0.01, verbose=False).fit(df, target="is_fraud")
    assert det.metrics["recall"] > 0.8
    pred = det.predict(df.drop(columns="is_fraud").head(10))
    assert {"anomaly_score", "is_anomaly"} <= set(pred.columns)
    assert not det.explain(df.drop(columns="is_fraud"), n=3).empty
    det.save(tmp_path / "a.joblib")
    assert gl.load(tmp_path / "a.joblib").score({"amount": 10.0, "hour": 12, "merchant": "fuel",
                                                 "km_from_home": 2.0})[0] < 0


# ---------------------------------------------------------------- auto
def test_auto_picks_the_right_model():
    assert isinstance(gl.auto(datasets.load("product_reviews", n=200), target="sentiment",
                              verbose=False), gl.TextClassifier)
    assert isinstance(gl.auto(datasets.load("energy_load")[["timestamp", "load_mw"]].head(400),
                              target="load_mw", verbose=False), gl.Forecaster)
    assert isinstance(gl.auto(datasets.load("crop_yield", n=150), target="yield_tonnes_per_ha",
                              models=["linear_regression"], verbose=False), gl.MLModelAnalysis)
    assert isinstance(gl.auto(datasets.load("machine_sensors", n=200).drop(columns="failure"),
                              verbose=False), gl.AnomalyDetector)


# ---------------------------------------------------------------- report / deploy
def test_reports(tmp_path, patients):
    m = gl.MLModelAnalysis(models=["logistic_regression"], verbose=False).fit(patients, "heart_disease")
    html = m.report(tmp_path / "r.html").read_text()
    assert "What drives the predictions" in html and "<svg" in html
    fc = gl.Forecaster(horizon=5, verbose=False).fit(
        datasets.load("energy_load").head(300), target="load_mw")
    assert "data:image/png;base64" in gl.make_report(fc, tmp_path / "f.html").read_text()


def test_fastapi_app_and_export(tmp_path, patients):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from gurulearn.deploy import build_fastapi

    m = gl.MLModelAnalysis(models=["logistic_regression"], verbose=False).fit(patients, "heart_disease")
    client = TestClient(build_fastapi(m))
    assert client.get("/").json()["inputs"][0]["name"] == "age"
    row = patients.drop(columns="heart_disease").iloc[0].to_dict()
    out = client.post("/predict", json={"rows": [row]}).json()
    assert out["predictions"][0] in ("yes", "no")
    folder = m.export_app(tmp_path / "app", kind="fastapi")
    assert {"app.py", "model.joblib", "requirements.txt", "Dockerfile"} <= {p.name for p in folder.iterdir()}


# ---------------------------------------------------------------- enhancer
def test_image_enhancer(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.RandomState(0)
    img = (rng.rand(64, 80, 3) * 255).astype("uint8")
    for preset in gl.ImageEnhancer.presets():
        out = gl.ImageEnhancer(preset).enhance(img)
        assert out.shape[:2] == img.shape[:2]
    cv2.imwrite(str(tmp_path / "in.png"), img)
    res = gl.ImageEnhancer("document").process(tmp_path / "in.png", tmp_path / "out", compare=True,
                                               verbose=False)
    assert res.output_path.exists() and res.comparison_path.exists()
    with pytest.raises(ValueError):
        gl.ImageEnhancer(steps=["nope"])


def _tiny_pdf(text: str) -> bytes:
    """A one-page PDF with a line of text (no PDF library needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_qa_agent_from_files(tmp_path):
    pytest.importorskip("pypdf")
    pytest.importorskip("langchain_community")
    pytest.importorskip("faiss")
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models import FakeListLLM

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.pdf").write_bytes(_tiny_pdf("Employees get 12 sick days per year."))
    (docs / "notes.txt").write_text("The office opens at 9am.")
    records = gl.load_documents(docs)
    assert any("12 sick days" in r["text"] and r.get("page") == 1 for r in records)

    agent = gl.QAAgent.from_files(docs, llm=FakeListLLM(responses=["12"] * 3),
                                  embeddings=DeterministicFakeEmbedding(size=16),
                                  db_location=tmp_path / "db", k=2)
    res = agent.ask("How many sick days?", return_sources=True)
    assert res["answer"] == "12" and len(res["sources"]) == 2
    assert agent.add_files(docs / "notes.txt") == 1


def test_llm_provider_errors_are_helpful():
    pytest.importorskip("langchain_community")
    import importlib.util

    from gurulearn.AgentQA import make_embeddings, make_llm

    if importlib.util.find_spec("langchain_cohere") is None:
        with pytest.raises(ImportError, match="langchain-cohere"):
            make_llm("cohere:command-r")
    assert len(make_embeddings("fake:8").embed_query("hi")) == 8
