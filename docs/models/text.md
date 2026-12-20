# Text — `TextClassifier`

```python
clf = gl.TextClassifier(embeddings=None, models=None, class_weight="balanced",
                        language=None, metric="f1").fit(df, target="label", text="text")
clf = gl.TextClassifier().fit(list_of_texts, labels=list_of_labels)
clf.predict(["..."]); clf.predict_proba(["..."]); clf.top_words(); clf.evaluate()
```

Default: word and character TF-IDF with logistic regression, linear SVM and naive Bayes compared by cross-validation. `embeddings="sentence-transformers/all-MiniLM-L6-v2"` (or a multilingual model such as `paraphrase-multilingual-MiniLM-L12-v2`) uses semantic embeddings instead.
