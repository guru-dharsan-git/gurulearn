# Getting started

## Install

```bash
pip install gurulearn            # tables, text, forecasting, anomalies
pip install "gurulearn[full]"      # everything (images, audio, documents, apps ...)
```

## Your first model in five lines

```python
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("heart_disease")          # or gl.read("your_file.csv")
model = gl.auto(df, target="heart_disease")  # chooses the right model type
print(model.evaluate())
print(model.predict(df.drop(columns="heart_disease").head()))
```

## The same five methods everywhere

| Method | What it does |
|---|---|
| `fit(data, target=...)` | Train. Returns the model, so you can chain calls. |
| `predict(...)` | Predict for one row (a dict), many rows (a DataFrame), texts, image paths ... |
| `evaluate(data=None, target=...)` | Metrics on the held-out split, or on new labelled data. |
| `save(path)` | Save to disk. |
| `Model.load(path)` / `gl.load(path)` | Load it back (`gl.load` works out the type). |

Most models also offer `explain()`, `report()`, `serve()` and `export_app()`.

## What does `gl.auto` choose?

| Data | Model |
|---|---|
| Folder of images in class sub-folders | `ImageClassifier` |
| Folder of audio clips in class sub-folders | `AudioRecognition` |
| Folder of PDFs / Word / text files | `QAAgent` |
| Table with a date column and a numeric target | `Forecaster` |
| Table whose input is one free-text column | `TextClassifier` |
| Any other table with a target | `MLModelAnalysis` |
| Table without a target | `AnomalyDetector` |

Force a choice with `task="tabular" | "text" | "forecast" | "anomaly" | "image" | "audio" | "documents"`.
