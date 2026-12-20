"""Check a messy dataset for leakage and other problems, fix it, then train."""
import numpy as np
import pandas as pd

import gurulearn as gl

rng = np.random.default_rng(0)
n = 800
df = pd.DataFrame({
    "patient_id": np.arange(n),
    "age": rng.integers(18, 90, n),
    "income": [f"${v:,}" for v in rng.integers(10_000, 150_000, n)],   # numbers stored as text
    "city": rng.choice(["Chennai", "chennai ", "Delhi", "?"], n),        # typos and '?'
    "visit": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
    "lab": np.where(rng.random(n) < 0.05, -999, rng.normal(5, 1, n)),   # -999 means unknown
})
df["readmitted"] = np.where(rng.random(n) < 0.25 + 0.004 * (df.age - 50), "yes", "no")
df["discharge_code"] = df["readmitted"].map({"yes": "R1", "no": "H0"})  # recorded after the outcome

checkup = gl.check(df, target="readmitted")
print(checkup)

clean = checkup.fix()
print("\nFixes:", *checkup.fixes_applied, sep="\n  - ")
checkup.report("data_checkup.html")

model = gl.auto(clean, target="readmitted", verbose=False)
print("\nHonest test scores:", model.evaluate())
