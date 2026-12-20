"""Tests for hardware selection (CUDA / ROCm / CPU) and the Data Doctor."""

import types

import numpy as np
import pandas as pd
import pytest

import gurulearn as gl
from gurulearn import device as dev


def _fake_torch(cuda=False, hip=None, mps=False):
    return types.SimpleNamespace(
        version=types.SimpleNamespace(hip=hip, cuda=None if hip else "12.4"),
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        xpu=None,
    )


def test_backend_detection():
    assert dev.torch_backend(_fake_torch()) == "cpu"
    assert dev.torch_backend(_fake_torch(cuda=True)) == "cuda"
    assert dev.torch_backend(_fake_torch(cuda=True, hip="6.4")) == "rocm"
    assert dev.torch_backend(_fake_torch(mps=True)) == "mps"


def test_resolve_rocm_aliases(monkeypatch):
    monkeypatch.delenv("GURULEARN_DEVICE", raising=False)
    rocm = _fake_torch(cuda=True, hip="6.4")
    assert dev.resolve_device_name(None, rocm) == "cuda"
    assert dev.resolve_device_name("auto", rocm) == "cuda"
    for alias in ("rocm", "amd", "hip", "gpu"):
        assert dev.resolve_device_name(alias, rocm) == "cuda"
    assert dev.resolve_device_name("rocm:1", rocm) == "cuda:1"
    with pytest.raises(RuntimeError):
        dev.resolve_device_name("nvidia", rocm)
    with pytest.raises(RuntimeError):
        dev.resolve_device_name("rocm", _fake_torch(cuda=True))     # CUDA build
    with pytest.raises(RuntimeError):
        dev.resolve_device_name("amd", _fake_torch())               # no GPU
    assert dev.resolve_device_name("cpu", rocm) == "cpu"


def test_env_override(monkeypatch):
    monkeypatch.setenv("GURULEARN_DEVICE", "cpu")
    assert dev.resolve_device_name(None, _fake_torch(cuda=True, hip="6.4")) == "cpu"


def test_gpu_info_runs():
    info = gl.gpu_info(verbose=False)
    assert "torch" in info and "tensorflow" in info


def test_image_classifier_uses_device_module():
    pytest.importorskip("torchvision")
    clf = gl.ImageClassifier(device="cpu")
    assert str(clf.device) == "cpu"
    assert clf.device == gl.get_device("cpu")


def _messy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "patient_id": np.arange(n),
        "age": rng.integers(18, 90, n),
        "income": [f"${v:,}" for v in rng.integers(10_000, 150_000, n)],
        "city": rng.choice(["Chennai", "chennai ", "Delhi", "?"], n),
        "visit": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
        "lab": np.where(rng.random(n) < 0.05, -999, rng.normal(5, 1, n)),
        "ward": "A",
    })
    df["readmitted"] = np.where(rng.random(n) < 0.3, "yes", "no")
    df["discharge_code"] = df["readmitted"].map({"yes": "R1", "no": "H0"})  # leaks the answer
    return pd.concat([df, df.head(10)], ignore_index=True)


def test_check_finds_problems():
    r = gl.check(_messy(), target="readmitted")
    found = {i.check for i in r.issues}
    for expected in ("target_leakage", "id_column", "duplicate_rows", "numbers_as_text",
                     "placeholder_missing", "inconsistent_categories", "dates_as_text",
                     "sentinel_values", "constant_column"):
        assert expected in found, expected
    leak = next(i for i in r.issues if i.check == "target_leakage")
    assert leak.columns == ["discharge_code"] and leak.severity == "critical"
    assert not r.ok and r.score < 50
    assert "Health score" in str(r)


def test_fix_repairs_data():
    r = gl.check(_messy(), target="readmitted")
    clean = r.fix()
    assert "discharge_code" not in clean and "patient_id" not in clean and "ward" not in clean
    assert pd.api.types.is_numeric_dtype(clean["income"])
    assert "visit_year" in clean and clean["visit_month"].max() == 12
    assert not (clean["lab"] == -999).any()
    assert set(clean["city"].dropna()) == {"Chennai", "Delhi"}
    assert not clean.duplicated().any()
    assert r.fixes_applied
    again = gl.check(clean, target="readmitted")
    assert again.ok and again.score > r.score


def test_clean_dataset_has_no_false_alarms():
    df = gl.datasets.load("loan_default")
    r = gl.check(df, target="defaulted")
    assert r.ok
    assert not [i for i in r.issues if i.severity != "info"]


def test_test_set_checks():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"x": rng.normal(size=800), "c": rng.choice(list("abc"), 800)})
    train["y"] = (train.x > 0).astype(int)
    test = train.sample(100, random_state=0).copy()
    test["x"] = test["x"] + 2
    test["c"] = "zzz"
    test = pd.concat([test, train.head(30)])
    found = {i.check for i in gl.check(train, target="y", test=test).issues}
    assert {"distribution_shift", "unseen_categories", "train_test_overlap"} <= found


def test_report_and_frame(tmp_path):
    r = gl.check(_messy(), target="readmitted")
    path = r.report(tmp_path / "checkup.html")
    text = path.read_text(encoding="utf-8")
    assert "Health score" in text and "discharge_code" in text
    assert len(r.to_frame()) == len(r.issues)
    assert r.to_dict()["score"] == r.score


def test_check_without_target_and_bad_target():
    assert gl.check(pd.DataFrame({"a": range(50), "b": [1.0] * 50})).issues
    with pytest.raises(KeyError):
        gl.check(pd.DataFrame({"a": [1, 2]}), target="nope")
