# Benchmarks

Every number here comes from a script in [`benchmarks/`](https://github.com/guru-dharsan-git/gurulearn/tree/main/benchmarks) that you can run yourself.

## Does the Data Doctor find real problems?

[`data_doctor.py`](https://github.com/guru-dharsan-git/gurulearn/blob/main/benchmarks/data_doctor.py) takes four real scikit-learn tables (breast cancer, wine, iris, diabetes) and plants one known problem at a time. A problem counts as found only when the right check names the right column.

| Planted problem | Found |
|---|---|
| a column that contains the answer | 4 of 4 |
| an ID column | 4 of 4 |
| numbers stored as text | 4 of 4 |
| `?` used for missing values | 4 of 4 |
| -999 used for missing values | 4 of 4 |
| one category spelled two ways | 4 of 4 |
| a constant column | 4 of 4 |
| an almost empty column | 4 of 4 |
| duplicated rows | 4 of 4 |
| same row, different answers | 4 of 4 |
| training rows repeated in the test set | 4 of 4 |
| a shifted column in the test set | 4 of 4 |
| **All** | **48 of 48** |

On the untouched tables the only warning was that wine and iris are small (under 200 rows), which is true.

These are typical, clear-cut cases, chosen by the authors of the check. Subtle problems, such as a leak spread over several columns, can still be missed.

## How accurate is `gl.auto`?

[`tabular.py`](https://github.com/guru-dharsan-git/gurulearn/blob/main/benchmarks/tabular.py) trains on 12 public tables, next to two well-known AutoML libraries and a plain random forest. Each cell is the mean test score of three random 80/20 splits (accuracy for classification, R² for regression) and the mean training time.

| Dataset | Rows | gurulearn 7.0.0 | FLAML 2.8.0 | AutoGluon 1.6.4 | Random forest |
|---|---|---|---|---|---|
| titanic (classification) | 891 | 0.840 (12s) | 0.821 (30s) | 0.821 (6s) | 0.808 (0s) |
| telco_churn (classification) | 7,043 | 0.810 (23s) | 0.801 (30s) | 0.804 (13s) | 0.785 (3s) |
| german_credit (classification) | 1,000 | 0.748 (17s) | 0.758 (30s) | 0.753 (9s) | 0.763 (0s) |
| adult_income (classification) | 48,842 | 0.875 (31s) | 0.875 (32s) | 0.877 (32s) | 0.857 (19s) |
| pima_diabetes (classification) | 768 | 0.775 (10s) | 0.771 (30s) | 0.758 (4s) | 0.758 (0s) |
| breast_cancer (classification) | 569 | 0.977 (9s) | 0.959 (30s) | 0.953 (5s) | 0.959 (0s) |
| digits (classification) | 1,797 | 0.979 (40s) | 0.953 (31s) | 0.974 (18s) | 0.976 (0s) |
| abalone (regression) | 4,177 | 0.557 (31s) | 0.557 (30s) | 0.564 (8s) | 0.554 (1s) |
| insurance (regression) | 1,338 | 0.880 (11s) | 0.885 (30s) | 0.881 (4s) | 0.857 (0s) |
| california_housing (regression) | 20,640 | 0.827 (30s) | 0.845 (33s) | 0.849 (35s) | 0.821 (6s) |
| auto_mpg (regression) | 398 | 0.890 (9s) | 0.893 (30s) | 0.898 (5s) | 0.887 (0s) |
| diamonds (regression) | 53,940 | 0.981 (32s) | 0.982 (33s) | 0.982 (34s) | 0.981 (12s) |
| **Mean score** | | **0.845** | **0.842** | **0.843** | **0.834** |
| **Mean seconds** | | 21 | 31 | 14 | 3 |

**In short: about the same accuracy as FLAML and AutoGluon at a 30-second budget.** The differences between the three are mostly smaller than the differences between splits, so don't read a winner into them. AutoGluon was the fastest of the three here, and both it and FLAML did better on California housing, a larger regression table. The random forest needs almost no time and is close on many tables.

How it was run:

- Everyone got the same raw columns and splits, default settings, a budget of 30 seconds per training and two CPU cores (December 2026). AutoGluon was installed as `autogluon.tabular[lightgbm,xgboost,catboost]`, so without its neural networks. gurulearn was the base install, without XGBoost or LightGBM.
- FLAML 2.8.0 fails with scikit-learn 1.10, so it ran with scikit-learn 1.7.2.
- Eight of the tables (Titanic, Telco churn, German credit, adult income, abalone, insurance, California housing, auto MPG) were also used while developing version 7. The other four were not.
- AutoGluon is built to gain from longer budgets and stronger presets, which this test doesn't show.
- The `alive` column of Titanic was removed for everyone, because it contains the answer.

All 144 results are in [`results.jsonl`](https://github.com/guru-dharsan-git/gurulearn/blob/main/benchmarks/results.jsonl).

## How much faster is it than version 6.3.0?

Training on 80% of the table with two CPU cores:

| Dataset | Rows | 6.3.0 | 7.0.0 |
|---|---|---|---|
| Telco churn | 7,043 | stopped after 250 s | 23 s |
| Adult income | 48,842 | stopped after 250 s | 31 s |
| California housing | 20,640 | 129 s | 30 s |
