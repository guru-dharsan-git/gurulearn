# Anomaly detection — `AnomalyDetector`

```python
det = gl.AnomalyDetector(method="isolation_forest", contamination=0.02, drop_columns=["id"])
det.fit(df)                                # no labels needed
det.predict(new_df)                        # + anomaly_score, is_anomaly
det.score(rows); det.top_anomalies(df, n=20); det.explain(df)
det.evaluate(labelled_df, target="is_fraud")
```
Methods: `isolation_forest`, `lof`, `one_class_svm`, or any scikit-learn outlier detector.
