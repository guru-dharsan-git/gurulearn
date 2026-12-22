"""Accuracy and time of gl.auto next to other tabular AutoML libraries.

Every system gets the same raw CSV columns, the same train/test splits and its
default settings; the only thing set is the time budget. Run one system at a
time, each in its own virtual environment, then print the table:

    python benchmarks/tabular.py run gurulearn --out results.jsonl
    python benchmarks/tabular.py run flaml     --out results.jsonl
    python benchmarks/tabular.py run autogluon --out results.jsonl
    python benchmarks/tabular.py run forest    --out results.jsonl
    python benchmarks/tabular.py table results.jsonl

Score: accuracy for classification, R2 for regression (higher is better).
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

RAW = "https://raw.githubusercontent.com"
JB = f"{RAW}/jbrownlee/Datasets/master"
SB = f"{RAW}/mwaskom/seaborn-data/master"
# name: (source, target column, task, columns to drop because they contain the answer)
DATASETS = {
    "titanic": (f"{SB}/titanic.csv", "survived", "classification", ["alive"]),
    "telco_churn": (f"{RAW}/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
                    "Churn", "classification", []),
    "german_credit": (f"{JB}/german.csv", "20", "classification", []),
    "adult_income": (f"{JB}/adult-all.csv", "14", "classification", []),
    "pima_diabetes": (f"{JB}/pima-indians-diabetes.csv", "8", "classification", []),
    "breast_cancer": ("sklearn:load_breast_cancer", "target", "classification", []),
    "digits": ("sklearn:load_digits", "target", "classification", []),
    "abalone": (f"{JB}/abalone.csv", "8", "regression", []),
    "insurance": (f"{RAW}/stedy/Machine-Learning-with-R-datasets/master/insurance.csv",
                  "charges", "regression", []),
    "california_housing": (f"{RAW}/ageron/handson-ml2/master/datasets/housing/housing.csv",
                           "median_house_value", "regression", []),
    "auto_mpg": (f"{SB}/mpg.csv", "mpg", "regression", []),
    "diamonds": (f"{SB}/diamonds.csv", "price", "regression", []),
}


def load(name: str, cache: Path) -> pd.DataFrame:
    source, _, _, drop = DATASETS[name]
    path = cache / f"{name}.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        if source.startswith("sklearn:"):
            import sklearn.datasets as d

            df = getattr(d, source.split(":")[1])(as_frame=True).frame
        else:
            df = pd.read_csv(source, header=None if source.startswith(JB) else 0)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str)
    return df.drop(columns=drop)


def run_gurulearn(train, test, target, task, budget, seed):
    import gurulearn as gl

    model = gl.MLModelAnalysis(task_type=task, time_budget=budget, random_state=seed, verbose=False)
    model.fit(train, target)
    return model.predict(test.drop(columns=[target])), gl.__version__


def run_flaml(train, test, target, task, budget, seed):
    import flaml

    model = flaml.AutoML()
    model.fit(train.drop(columns=[target]), train[target], task=task, time_budget=budget,
              metric="accuracy" if task == "classification" else "r2", seed=seed, verbose=0)
    return model.predict(test.drop(columns=[target])), flaml.__version__


def run_autogluon(train, test, target, task, budget, seed):
    import autogluon.common
    from autogluon.tabular import TabularPredictor

    kind = "regression" if task == "regression" else (
        "binary" if train[target].nunique() == 2 else "multiclass")
    with tempfile.TemporaryDirectory() as tmp:
        model = TabularPredictor(target, problem_type=kind, path=tmp, verbosity=0,
                                 eval_metric="accuracy" if task == "classification" else "r2")
        model.fit(train, time_limit=budget)
        return model.predict(test.drop(columns=[target])), autogluon.common.__version__


def run_forest(train, test, target, task, budget, seed):
    """Baseline: one-hot encoding and a default random forest."""
    import sklearn
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    prep = ColumnTransformer([
        ("num", SimpleImputer(), make_column_selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number"))])
    forest = RandomForestClassifier if task == "classification" else RandomForestRegressor
    model = make_pipeline(prep, forest(random_state=seed, n_jobs=-1))
    model.fit(train.drop(columns=[target]), train[target])
    return model.predict(test.drop(columns=[target])), sklearn.__version__


SYSTEMS = {"gurulearn": run_gurulearn, "flaml": run_flaml, "autogluon": run_autogluon,
           "forest": run_forest}


def run(args) -> None:
    warnings.filterwarnings("ignore")
    for name in args.datasets or DATASETS:
        _, target, task, _ = DATASETS[name]
        df = load(name, Path(args.cache))
        for seed in range(args.seeds):
            y = df[target]
            train, test = train_test_split(df, test_size=0.2, random_state=seed,
                                           stratify=y if task == "classification" else None)
            row = {"system": args.system, "dataset": name, "task": task, "rows": len(df), "seed": seed,
                   "budget": args.budget}
            start = time.perf_counter()
            try:
                pred, row["version"] = SYSTEMS[args.system](train.copy(), test.copy(), target, task,
                                                            args.budget, seed)
                row["seconds"] = round(time.perf_counter() - start, 1)
                metric = accuracy_score if task == "classification" else r2_score
                row["score"] = round(float(metric(test[target], pred)), 4)
            except Exception as e:  # a failure is a result too
                row["seconds"], row["error"] = round(time.perf_counter() - start, 1), repr(e)[:200]
            print(row, flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")


def table(args) -> None:
    df = pd.DataFrame([json.loads(line) for line in Path(args.results).read_text().splitlines()])
    systems = [s for s in SYSTEMS if s in set(df["system"])]
    print("| Dataset | Rows | " + " | ".join(systems) + " |")
    print("|---|---|" + "---|" * len(systems))
    for name in DATASETS:
        part = df[df["dataset"] == name]
        if part.empty:
            continue
        cells = []
        for s in systems:
            p = part[part["system"] == s]
            if p.empty or p["score"].isna().all():
                cells.append("failed")
            else:
                cells.append(f"{p['score'].mean():.3f} ({p['seconds'].mean():.0f}s)")
        print(f"| {name} ({part['task'].iloc[0]}) | {part['rows'].iloc[0]:,} | " + " | ".join(cells) + " |")
    print("| **Mean score** | | " + " | ".join(
        f"**{statistics.mean(df[df.system == s].groupby('dataset').score.mean()):.3f}**" for s in systems) + " |")
    print("| **Mean seconds** | | " + " | ".join(
        f"{df[df.system == s].seconds.mean():.0f}" for s in systems) + " |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("system", choices=list(SYSTEMS))
    r.add_argument("--datasets", nargs="*", choices=list(DATASETS))
    r.add_argument("--budget", type=int, default=30, help="seconds per fit")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--cache", default="benchmarks/data")
    r.add_argument("--out", default="benchmarks/results.jsonl")
    r.set_defaults(func=run)
    t = sub.add_parser("table")
    t.add_argument("results")
    t.set_defaults(func=table)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
