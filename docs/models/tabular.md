# Tables (AutoML) — `MLModelAnalysis`

```python
model = gl.MLModelAnalysis(
    task_type="auto",            # or "classification" / "regression"
    metric=None,                 # accuracy | f1 | recall | precision | roc_auc | r2 | mae | rmse | mape | sklearn scorer | function
    class_weight=None,           # "balanced" or {label: weight}
    models=None,                 # list of built-in names, an estimator, or {name: estimator}
    preprocessor=None,           # your own sklearn transformer
    text_columns=None,           # free-text columns (auto-detected), [] to disable
    cv=5, random_state=42, verbose=True,
).fit(data, target="y", test_size=0.2, drop_columns=["id"])
```

Built-in models: linear/logistic regression, decision tree, random forest, gradient boosting, SVM, k-NN, AdaBoost, MLP, plus XGBoost and LightGBM when installed. Add any other with `model.add_model(name, estimator)`.

Results: `model.result.metrics`, `model.model_scores`, `model.evaluate()`, `model.predict_proba()`, `model.explain()`, `model.feature_importance()`.
