# Tables (AutoML) — `MLModelAnalysis`

```python
model = gl.MLModelAnalysis(
    task_type="auto",            # or "classification" / "regression"
    metric=None,                 # accuracy | f1 | recall | precision | roc_auc | r2 | mae | rmse | mape | sklearn scorer | function
    class_weight=None,           # "balanced" or {label: weight}
    models=None,                 # list of built-in names, an estimator, or {name: estimator}
    preprocessor=None,           # your own sklearn transformer
    text_columns=None,           # free-text columns (auto-detected), [] to disable
    time_budget=60,              # seconds for comparing models, None for no limit
    auto_clean=True,             # drop ID-like and empty columns, read "1,200" as a number
    check_leakage=True,          # warn when one column gives away the target
    blend=True,                  # also try the average of the three best models
    refit=True,                  # after measuring, train once more on all rows
    cv=5, random_state=42, verbose=True,
).fit(data, target="y", test_size=0.2, drop_columns=["id"])
```

Built-in models: linear/logistic regression, decision tree, random forest, extra trees, histogram gradient boosting, gradient boosting, SVM, k-NN, AdaBoost, MLP, plus XGBoost and LightGBM when installed. Add any other with `model.add_model(name, estimator)`.

Results: `model.result.metrics`, `model.model_scores`, `model.evaluate()`, `model.predict_proba()`, `model.explain()`, `model.feature_importance()`.

## How the model is chosen

1. 20% of the rows are set aside for `evaluate()` (`test_size=`).
2. With up to 4,000 training rows, every candidate is cross-validated. With more, candidates are first compared on a sample of 2,000 rows, and the best four are cross-validated on up to 20,000.
3. SVM and MLP are skipped above 4,000 training rows, and k-NN and classic gradient boosting above 10,000, because their training time grows too fast. Name them in `models=` to use them anyway.
4. The winner is trained on the other 80% and measured on the rows set aside. That is the result `evaluate()` reports.
5. The same model is then trained once more on all rows, so that the model you use has seen all your data (`refit=False` skips this).

`model.model_scores` has the scores of the full comparison and `model.screening_scores` those of the sample. The choice is repeatable for the same `random_state`, except when `time_budget` cuts it short on a slow computer.

## Leaked answers

If one column predicts the target almost perfectly, training still finishes, but you get a `gl.DataLeakageWarning` and the columns are listed in `model.leaky_columns_`. Ask yourself whether you will know that value at the time of prediction. If not, pass `drop_columns=`. To make it an error in a pipeline: `warnings.simplefilter("error", gl.DataLeakageWarning)`.

## Classic method names

The method names from gurulearn 5 and 6.0 keep working.

### Data Loading

```python
from gurulearn import MLModelAnalysis

ml = MLModelAnalysis(
    task_type="auto",              # "auto", "regression", "classification"
    auto_feature_engineering=True  # Extract date features
)

# From CSV
result = ml.train_and_evaluate(
    csv_file="data.csv",
    target_column="price",
    test_size=0.2,
    model_name=None,               # Auto-select best model
    save_path="model.joblib"
)
```

### Available Models

**Regression**: `linear_regression`, `decision_tree`, `random_forest`, `gradient_boosting`, `svm`, `knn`, `ada_boost`, `mlp`, `xgboost`*, `lightgbm`*

**Classification**: `logistic_regression`, `decision_tree`, `random_forest`, `gradient_boosting`, `svm`, `knn`, `ada_boost`, `mlp`, `xgboost`*, `lightgbm`*

*Optional dependencies

### Prediction

```python
# Load and predict
ml.load_model("model.joblib")

# From dictionary
prediction = ml.predict({"feature1": 42, "category": "A"})

# From DataFrame
predictions = ml.predict(test_df)

# Compare all models
comparison = ml.compare_models("data.csv", "target", cv=5)
```
