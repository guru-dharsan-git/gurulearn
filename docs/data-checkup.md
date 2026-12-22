# Data Doctor: check your data before you train

`gl.check` looks for the data problems that most often make a model look good in testing and then fail in real use, explains each one in plain words, and can fix the safe ones.

```python
import gurulearn as gl

checkup = gl.check("patients.csv", target="readmitted")
checkup                      # summary sorted by severity, with a 0-100 health score
clean = checkup.fix()        # DataFrame with the safe fixes applied
checkup.fixes_applied        # what fix() did
checkup.report("data_checkup.html")
model = gl.auto(clean, target="readmitted")
```

Compare training data with test or new data:

```python
gl.check(train_df, target="price", test=new_month_df)
```

## What it checks

| Severity | Check | Meaning |
|---|---|---|
| critical | `target_leakage` | a column predicts the target almost perfectly on its own (or is a copy / relabel of it) |
| critical | `train_test_overlap` | test rows that also appear in training |
| critical | `test_missing_columns` | the test data lacks training columns |
| critical | `singleton_class`, `constant_target`, `too_small`, `empty` | nothing (reliable) to learn |
| warning | `possible_leakage` | a column is suspiciously strong on its own |
| warning | `id_column`, `constant_column`, `mostly_missing` | columns that carry no real signal |
| warning | `duplicate_rows`, `conflicting_labels` | copied rows, identical rows with different labels |
| warning | `numbers_as_text`, `placeholder_missing`, `sentinel_values`, `inconsistent_categories` | messy values |
| warning | `class_imbalance`, `rare_classes`, `missing_target`, `small`, `wide` | target and size problems |
| warning | `distribution_shift`, `unseen_categories` | test data differs from training |
| info | `dates_as_text`, `free_text`, `high_cardinality`, `redundant_feature`, `near_constant`, `mixed_types`, `missing_values`, `skewed_target`, `target_in_name` | worth knowing |

`fix()` only does safe repairs: placeholders and sentinel numbers become missing values, text numbers become numbers, text dates become year / month / day / weekday columns, spellings are merged, and leaking, ID, constant, almost-empty and redundant columns and duplicate rows are dropped. Use `fix(drop_leaky=False)` or `fix(exclude=["redundant_feature"])` to skip repairs.

## Options

```python
gl.check(df, target="y", task="regression", sample_size=10_000, leakage_threshold=0.98)
gl.DataDoctor(sample_size=50_000).check(df, target="y")
```

The leakage scan trains a small decision tree on each column alone (cross-validated on a sample), so it takes a few seconds on large tables.

To stop a pipeline or a build when the data is bad, use `checkup.raise_if_bad()` or `gurulearn check`: see [Data checks in CI](ci.md).
