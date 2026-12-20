# Recipes by field

Each recipe has a runnable script in [`examples/`](https://github.com/guru-dharsan-git/gurulearn/tree/main/examples) that uses built-in sample data.

## Healthcare
* **Disease risk** — `MLModelAnalysis(metric="recall", class_weight="balanced")`. In medicine a missed case usually costs more than a false alarm, so choose models by recall.
* **Triage / clinical notes** — `TextClassifier().fit(notes, target="department", text="note")`.
* **Admissions & bed planning** — `Forecaster(horizon=14).fit(df, target="admissions", id_column="ward")`.
* **Scans** — `ImageEnhancer("xray" | "ct" | "mri" | "ultrasound")`, then `ImageClassifier`.

## Finance
* **Credit / loan default** — imbalanced classification: `metric="f1"`, `class_weight="balanced"`, `predict_proba` for risk scores.
* **Fraud** — `AnomalyDetector(contamination=0.01)` works without labels; `evaluate(target="is_fraud")` once you have some.
* **Cash-flow / price forecasting** — `Forecaster`.

## Education
* **Student performance** — regression with `explain()` to see what helps (study hours, attendance, sleep).
* **Feedback / essays** — `TextClassifier` for topic or sentiment.

## Retail & business
* **Demand forecasting** per store or product — `Forecaster(id_column="store")`.
* **Churn** — `MLModelAnalysis(metric="roc_auc")` and `predict_proba` to rank customers.
* **Reviews & tickets** — `TextClassifier`.

## Agriculture
* **Crop yield** — regression on rainfall, temperature, soil and fertiliser.
* **Plant disease** — `ImageClassifier` on leaf photos (`model_name="mobilenet"` for phones).

## Manufacturing & energy
* **Predictive maintenance** — `AnomalyDetector` on sensor data.
* **Load forecasting** — hourly `Forecaster`.
* **Defect detection** — `ImageClassifier` on product photos.

## Research
* **Model comparison** — `MLModelAnalysis(cv=10).compare_models(df, target_column=...)`.
* **Literature Q&A** — `QAAgent.from_files("papers/")`.

## Legal, HR and administration
* **Ask questions about policies or contracts** — `QAAgent.from_files("policies/")`, running locally so documents never leave your machine.
* **Clean scanned documents** — `ImageEnhancer("document")`.
