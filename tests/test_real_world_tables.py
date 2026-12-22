"""Problems found by running gl.auto on well-known public tables."""

import warnings

import numpy as np
import pandas as pd
import pytest

import gurulearn as gl
from gurulearn.doctor import is_id_name


def fast(**kw):
    return gl.MLModelAnalysis(verbose=False, models=["decision_tree"], cv=2, **kw)


@pytest.fixture
def table():
    rng = np.random.RandomState(0)
    n = 400
    income = rng.lognormal(10, 0.5, n)
    y = (income + rng.normal(0, 8000, n) > np.median(income)).astype(int)
    return pd.DataFrame({
        "customerID": [f"{i:04d}-{rng.randint(1e6)}X" for i in range(n)],
        "income": [f"{v:,.2f}" for v in income],
        "zip": [f"0{rng.randint(1000, 1050)}" for _ in range(n)],
        "city": rng.choice(["a", "b", "c"], n),
        "empty": [None] * n,
        "bought": y,
    })


def test_ids_and_text_numbers_are_cleaned(table, tmp_path):
    table.loc[3, "income"] = " "  # the classic blank in the Telco churn table
    m = fast().fit(table, target="bought")
    assert m._feature_columns == ["income", "zip", "city"]
    assert m._numeric_text_columns == ["income"]  # leading zeros in zip mean it is a code
    assert m.evaluate()["accuracy"] > 0.6
    row = {"income": "45,000.00", "zip": "01001", "city": "a"}
    again = gl.load(m.save(tmp_path / "m.joblib"))
    assert again.predict(row)[0] == m.predict({**row, "income": 45000.0})[0]


def test_cleaning_can_be_turned_off(table):
    m = fast(auto_clean=False).fit(table.drop(columns="empty"), target="bought")
    assert "customerID" in m._feature_columns and m.cleaning_ == []


def test_warns_when_a_column_is_the_answer(table):
    table["outcome"] = table["bought"].map({1: "yes", 0: "no"})
    with pytest.warns(gl.DataLeakageWarning, match="outcome"):
        m = fast().fit(table, target="bought")
    assert m.leaky_columns_ == ["outcome"] and m.summary()["possible_leaks"] == ["outcome"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", gl.DataLeakageWarning)
        assert fast().fit(table, target="bought", drop_columns=["outcome"]).leaky_columns_ == []


def test_counts_are_numbers_not_classes():
    detect = gl.MLModelAnalysis(verbose=False)._detect_task_type
    rings = pd.Series(np.tile(np.arange(1, 29), 200))  # like abalone: 28 values, many rows
    assert detect(rings) == "regression"
    assert detect(pd.Series([0, 1] * 50)) == "classification"
    assert detect(pd.Series(np.tile(np.arange(10), 50))) == "classification"


@pytest.mark.parametrize("name,expected", [
    ("id", True), ("patient_id", True), ("customerID", True), ("Unnamed: 0", True),
    ("paid", False), ("humidity", False), ("idle_hours", False), ("grid", False)])
def test_id_names(name, expected):
    assert is_id_name(name) is expected


def test_doctor_keeps_amounts_whose_name_ends_in_id():
    df = pd.DataFrame({"paid": np.random.RandomState(0).normal(100, 5, 200), "y": [0, 1] * 100})
    assert "paid" in gl.check(df, target="y").fix().columns


def test_larger_tables_are_screened_first():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(4500, 4))
    df = pd.DataFrame(X, columns=list("abcd")).assign(y=3 * X[:, 0] + X[:, 1] ** 2)
    m = gl.MLModelAnalysis(verbose=False, blend=False, cv=3)
    m.regression_models = {k: v for k, v in m.regression_models.items()
                           if k in ("linear_regression", "decision_tree", "hist_gradient_boosting",
                                    "ada_boost", "svm", "knn")}
    m.fit(df.assign(z=0.0), target="y")  # 3,600 training rows: everything compared directly
    assert m.screening_scores == {} and "svm" in m.model_scores
    big = pd.concat([df] * 2, ignore_index=True)
    m.fit(big, target="y")
    assert len(m.model_scores) == 4 and len(m.screening_scores) == 5
    assert "svm" not in m.screening_scores  # too slow at this size
    assert m.evaluate()["r2"] > 0.9


def test_blend_and_time_budget():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(150, 3))
    df = pd.DataFrame(X, columns=list("abc")).assign(y=X[:, 0] + np.sin(X[:, 1]) + rng.normal(0, .3, 150))
    m = gl.MLModelAnalysis(verbose=False, cv=2, time_budget=None)
    m.regression_models = {k: m.regression_models[k] for k in ("linear_regression", "knn", "svm")}
    m.fit(df, target="y")
    assert "blend" in m.model_scores
    m.fit(df, target="y")  # a second fit starts from the original models
    assert "blend" in m.model_scores and len(m.model_scores) == 4
    hurry = gl.MLModelAnalysis(verbose=False, cv=2, time_budget=0).fit(df, target="y")
    assert len(hurry.model_scores) == 1 and hurry.is_fitted


def test_refit_uses_all_rows_but_reports_the_held_out_score():
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    df["y"] = rng.randint(0, 2, 200)  # pure noise: a tree memorises what it has seen
    m = fast().fit(df, target="y")
    assert m.evaluate(df)["accuracy"] == 1.0       # every row was learned in the end
    assert m.evaluate()["accuracy"] < 0.75         # and the reported score is still honest
    assert m.evaluate()["accuracy"] == m.result.metrics.test_accuracy
    assert fast(refit=False).fit(df, target="y").evaluate(df)["accuracy"] < 1.0
    # nothing drives noise: importance is measured on rows the model has not seen
    assert m.explain(method="permutation")["importance"].abs().max() < 0.2
