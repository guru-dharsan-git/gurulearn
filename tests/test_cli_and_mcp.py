import json
import warnings

import numpy as np
import pandas as pd
import pytest

import gurulearn as gl
from gurulearn.cli import main
from gurulearn.mcp_server import Tools, _quiet


@pytest.fixture
def folder(tmp_path):
    rng = np.random.RandomState(0)
    n = 300
    x = rng.normal(size=n)
    good = pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": (x + rng.normal(0, .7, n) > 0).astype(int)})
    good.to_csv(tmp_path / "good.csv", index=False)
    good.assign(answer=good["y"].map({1: "yes", 0: "no"})).to_csv(tmp_path / "bad.csv", index=False)
    return tmp_path


def test_check_exit_codes(folder, capsys):
    good, bad = str(folder / "good.csv"), str(folder / "bad.csv")
    assert main(["check", good, "--target", "y"]) == 0
    assert main(["check", good, bad, "--target", "y"]) == 1
    assert "target_leakage" in capsys.readouterr().out
    assert main(["check", bad, "--target", "y", "--ignore", "target_leakage"]) == 0
    assert main(["check", bad, "--target", "y", "--fail-on", "never"]) == 0
    assert main(["check", bad, "--target", "y", "--fail-on", "never", "--min-score", "99"]) == 1
    assert main(["check", str(folder / "missing.csv")]) == 2
    assert main(["check", good, "--target", "nope"]) == 2


def test_check_json_fix_and_github_output(folder, capsys, monkeypatch):
    bad = str(folder / "bad.csv")
    assert main(["check", bad, "-t", "y", "--json", "--fix", str(folder / "fixed.csv")]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out[0]["passed"] is False and out[0]["issues"]
    assert "answer" not in pd.read_csv(folder / "fixed.csv").columns
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(folder / "summary.md"))
    assert main(["check", bad, "-t", "y"]) == 1
    assert "::error title=gurulearn check::" in capsys.readouterr().err
    assert "bad.csv" in (folder / "summary.md").read_text(encoding="utf-8")


def test_raise_if_bad(folder):
    gl.check(folder / "good.csv", target="y").raise_if_bad()
    checkup = gl.check(folder / "bad.csv", target="y")
    with pytest.raises(gl.DataCheckError, match="target_leakage") as err:
        checkup.raise_if_bad()
    assert err.value.checkup is checkup
    with pytest.raises(ValueError):
        checkup.failures(fail_on="nonsense")


def test_train_and_predict_commands(folder, capsys):
    model, out = str(folder / "m.joblib"), folder / "p.csv"
    assert main(["train", str(folder / "good.csv"), "-t", "y", "-o", model, "--time-budget", "0"]) == 0
    assert main(["predict", model, str(folder / "good.csv"), "-o", str(out)]) == 0
    assert set(pd.read_csv(out)["prediction"]) <= {0, 1}
    assert main(["train", str(folder / "good.csv"), "-t", "nope"]) == 2


def test_mcp_tools_train_and_predict(folder):
    tools = Tools(folder, models=folder / "models")
    assert {f["path"] for f in tools.list_files()["files"]} == {"good.csv", "bad.csv"}
    json.dumps(tools.check_data("good.csv", target="y"))  # plain JSON types only
    from sklearn.linear_model import LogisticRegression

    gl.MLModelAnalysis(models=LogisticRegression(), verbose=False).fit(
        folder / "good.csv", target="y").save(folder / "models" / "m1.joblib")
    got = tools.predict("m1", rows=[{"x": 4.0, "z": 0}, {"x": -4.0, "z": 0}])
    assert [r["prediction"] for r in got["rows"]] == [1, 0]
    rows = tools.find_unusual_rows("good.csv", top=3)["unusual_rows"]
    assert len(rows) == 3 and "unusual_columns" in rows[0]


def test_mcp_tools_stay_inside_the_folder(folder):
    (folder / "data").mkdir()
    pd.DataFrame({"a": [1]}).to_csv(folder / "data" / "a.csv", index=False)
    try:
        (folder / "data" / "link.csv").symlink_to(folder / "good.csv")
    except OSError:  # Windows without developer mode; the path is then simply missing
        pass
    tools = Tools(folder / "data", models=folder / "models")
    for path in ("../good.csv", str(folder / "good.csv"), "link.csv", "https://example.com/a.csv",
                 "sqlite:///x.db"):
        with pytest.raises(ValueError):
            tools.check_data(path)
    for name in ("../m1", "a/b", ""):
        with pytest.raises(ValueError):
            tools.predict(name, rows=[{"x": 1}])


def test_mcp_wrapper_keeps_stdout_clean(capsys):
    def noisy():
        print("training ...")
        warnings.warn("careful", gl.DataLeakageWarning, stacklevel=1)
        return {"a": 1}

    assert _quiet(noisy, RuntimeError)() == {"a": 1, "warnings": ["careful"]}
    assert capsys.readouterr().out == ""
    with pytest.raises(RuntimeError, match="KeyError"):
        _quiet(lambda: {}["x"], RuntimeError)()


def test_mcp_server_lists_its_tools(folder):
    pytest.importorskip("mcp")
    import asyncio

    from gurulearn.mcp_server import build_server

    tools = asyncio.run(build_server(folder).list_tools())
    assert {t.name for t in tools} == set(Tools.ALL)
    assert all(t.description for t in tools)
