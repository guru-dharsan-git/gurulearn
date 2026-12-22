"""How many planted data problems does gl.check find, and how often is it wrong?

Takes real, clean scikit-learn tables, plants one known problem at a time and
checks that the matching issue is reported for the right column. The untouched
tables measure false alarms. Runs offline in under a minute:

    python benchmarks/data_doctor.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn.datasets as sd

import gurulearn as gl

TABLES = {"breast_cancer": sd.load_breast_cancer, "wine": sd.load_wine, "iris": sd.load_iris,
          "diabetes": sd.load_diabetes}


def leak(df, rng):
    y = df["target"]
    df["outcome_code"] = y.map(lambda v: f"R{v}") if y.nunique() < 10 else y * 1.8 + 32
    return df


def id_column(df, rng):
    df["record_id"] = rng.permutation(len(df)) + 1000
    return df


def text_numbers(df, rng):
    df[df.columns[0]] = [f"${v:,.3f}" for v in df[df.columns[0]]]
    return df


def placeholder(df, rng):
    col = df[df.columns[1]].round(2).astype(str).astype(object)
    col[rng.random(len(df)) < 0.05] = "?"
    df[df.columns[1]] = col
    return df


def sentinel(df, rng):
    col = df[df.columns[2]].copy()
    col[rng.random(len(df)) < 0.05] = -999
    df[df.columns[2]] = col
    return df


def spelling(df, rng):
    df["site"] = rng.choice(["North", "north ", "South", "East"], len(df))
    return df


def constant(df, rng):
    df["unit"] = "cm"
    return df


def mostly_empty(df, rng):
    df["comment"] = np.where(rng.random(len(df)) < 0.03, "ok", None)
    return df


def duplicates(df, rng):
    return pd.concat([df, df.sample(frac=0.1, random_state=1)], ignore_index=True)


def conflicts(df, rng):
    extra = df.sample(5, random_state=2)
    y = df["target"]
    extra["target"] = [(v + 1) % y.nunique() if y.nunique() < 10 else v + 50 for v in extra["target"]]
    return pd.concat([df, extra], ignore_index=True)


# problem: (function, issue names that count as found, column that must be named)
PLANTED = {
    "a column that contains the answer": (leak, {"target_leakage"}, "outcome_code"),
    "an ID column": (id_column, {"id_column"}, "record_id"),
    "numbers stored as text": (text_numbers, {"numbers_as_text"}, 0),
    "'?' used for missing values": (placeholder, {"placeholder_missing"}, 1),
    "-999 used for missing values": (sentinel, {"sentinel_values"}, 2),
    "one category spelled two ways": (spelling, {"inconsistent_categories"}, "site"),
    "a constant column": (constant, {"constant_column"}, "unit"),
    "an almost empty column": (mostly_empty, {"mostly_missing"}, "comment"),
    "duplicated rows": (duplicates, {"duplicate_rows"}, None),
    "same row, different answers": (conflicts, {"conflicting_labels"}, None),
}


def found(checkup, names, column) -> bool:
    return any(i.check in names and (column is None or column in i.columns) for i in checkup.issues)


def main() -> None:
    clean = {name: make(as_frame=True).frame for name, make in TABLES.items()}
    hits = total = 0
    print("| Planted problem | Found |\n|---|---|")
    for title, (plant, names, column) in PLANTED.items():
        got = []
        for df in clean.values():
            col = df.columns[column] if isinstance(column, int) else column
            got.append(found(gl.check(plant(df.copy(), np.random.default_rng(0)), target="target"), names, col))
        hits, total = hits + sum(got), total + len(got)
        print(f"| {title} | {sum(got)} of {len(got)} |")

    got = []
    for df in clean.values():  # train/test problems
        train, test = df.sample(frac=0.7, random_state=0), df.drop(df.sample(frac=0.7, random_state=0).index)
        mixed = pd.concat([test, train.sample(frac=0.1, random_state=0)])
        got.append(found(gl.check(train, target="target", test=mixed), {"train_test_overlap"}, None))
        shifted = test.copy()
        shifted[df.columns[0]] += 2 * df[df.columns[0]].std()
        got.append(found(gl.check(train, target="target", test=shifted), {"distribution_shift"}, df.columns[0]))
    print(f"| training rows repeated in the test set | {sum(got[0::2])} of {len(clean)} |")
    print(f"| a shifted column in the test set | {sum(got[1::2])} of {len(clean)} |")
    hits, total = hits + sum(got), total + len(got)
    print(f"| **All** | **{hits} of {total}** |\n")

    print("Reported on the untouched tables:")
    for name, df in clean.items():
        checkup = gl.check(df, target="target")
        serious = [f"{i.severity}: {i.check} {i.columns}" for i in checkup.issues if i.severity != "info"]
        print(f"- {name}: {checkup.score}/100, {serious or 'nothing serious'}")


if __name__ == "__main__":
    main()
