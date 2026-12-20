import numpy as np
import pandas as pd
import pytest

from gurulearn import MLModelAnalysis


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 160
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n),
        "income": rng.normal(50_000, 10_000, n),
        "city": rng.choice(["north", "south", "east"], n),
        "signup": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
    })
    df["price"] = df.age * 3.5 + df.income * 0.01 + (df.city == "north") * 20 + rng.normal(0, 1, n)
    return df


def test_numeric_columns_are_not_treated_as_dates(frame):
    found = MLModelAnalysis()._find_date_columns(frame, "price")
    assert found == ["signup"]


def test_regression_train_predict_save_load(frame, tmp_path):
    m = MLModelAnalysis()
    path = tmp_path / "m.joblib"
    res = m.train_and_evaluate(frame, "price", model_name="linear_regression", save_path=path)
    assert res.task_type == "regression"
    assert res.metrics.test_r2 > 0.99
    assert "age" in res.feature_names and "signup_year" in res.feature_names

    row = {"age": 30, "income": 50_000, "city": "north", "signup": "2021-03-04"}
    pred = m.predict(row)
    loaded = MLModelAnalysis().load_model(path)
    np.testing.assert_allclose(loaded.predict(row), pred)
    # Missing / extra columns are tolerated
    assert np.isfinite(loaded.predict({"age": 30, "income": 50_000, "extra": 1})).all()


def test_classification_with_string_labels(frame, tmp_path):
    frame["label"] = np.where(frame.price > frame.price.median(), "high", "low")
    data = frame.drop(columns=["price"])
    csv = tmp_path / "d.csv"
    data.to_csv(csv, index=False)
    m = MLModelAnalysis()
    res = m.train_and_evaluate(csv, "label", model_name="random_forest")
    assert res.task_type == "classification"
    assert res.metrics.test_accuracy > 0.7
    assert set(m.predict(data.drop(columns=["label"]).head(5))) <= {"high", "low"}


def test_auto_selection_and_compare(frame):
    small = frame.sample(80, random_state=0)
    m = MLModelAnalysis()
    m.regression_models = {k: m.regression_models[k] for k in ("linear_regression", "decision_tree")}
    res = m.train_and_evaluate(small, "price")
    assert res.model_name == "linear_regression"
    table = m.compare_models(small, "price", cv=3)
    assert list(table["Model"])[0] == "linear_regression"


def test_task_detection():
    m = MLModelAnalysis()
    assert m._detect_task_type(pd.Series([0.5, 1.25, 3.75] * 10)) == "regression"
    assert m._detect_task_type(pd.Series([0, 1, 1, 0] * 10)) == "classification"
    assert m._detect_task_type(pd.Series(["a", "b"] * 10)) == "classification"
    assert m._detect_task_type(pd.Series([True, False] * 10)) == "classification"


def test_missing_target_rows_are_dropped(frame):
    frame.loc[:9, "price"] = np.nan
    res = MLModelAnalysis().train_and_evaluate(frame, "price", model_name="linear_regression")
    assert np.isfinite(res.metrics.test_r2)


def test_bad_target_column(frame):
    with pytest.raises(ValueError, match="not found"):
        MLModelAnalysis().train_and_evaluate(frame, "nope")
