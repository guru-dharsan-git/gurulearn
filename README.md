# gurulearn

[![PyPI](https://img.shields.io/pypi/v/gurulearn.svg)](https://pypi.org/project/gurulearn/)
[![CI](https://github.com/guru-dharsan-git/gurulearn/actions/workflows/ci.yml/badge.svg)](https://github.com/guru-dharsan-git/gurulearn/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/gurulearn/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/guru-dharsan-git/gurulearn/blob/main/LICENSE)

**Go from a spreadsheet, a folder of images or a pile of PDFs to a working model, and find out when the result is too good to be true.** Everything runs on your own computer.

```bash
pip install gurulearn
```

```python
import gurulearn as gl

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
model = gl.auto(url, target="survived")
```

This model scores **100%**, which should worry you. gurulearn tells you why:

```text
DataLeakageWarning: Column 'alive' gives away 'survived' almost perfectly, so the scores are
probably too good to be true. Unless you will know the value before the outcome happens,
train again with drop_columns=['alive'].
```

```python
model = gl.auto(url, target="survived", drop_columns=["alive"])
model.evaluate()             # accuracy 0.82: the honest number
model.explain()              # which columns drive the predictions
model.report("report.html")  # one HTML file to share
model.save("model.joblib")   # gl.load("model.joblib") opens it again
```

## Why use it

- **It checks your data first.** Leaked answers, ID columns, `-999` codes, numbers stored as text, duplicates and drift are reported in plain words. It found [48 of 48 problems](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/benchmarks.md) planted in four real tables.
- **It guards your repository.** The same check runs as a command, a GitHub Action and a pre-commit hook, so broken data fails the build before it breaks a model.
- **One way to do everything.** Tables, text, forecasts, anomalies, images and audio share `fit`, `predict`, `evaluate`, `save` and `load`.
- **It stays small and private.** The base install is seven well-known packages (NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow, joblib). Heavy ones are optional. There is no account, API key or telemetry.
- **It works with your AI assistant.** `gurulearn mcp` gives Claude, Cursor and other assistants tools to check data, train and predict without uploading your files.
- **You can build on it.** MIT licensed, typed, and [versioned so that upgrades don't break you](https://github.com/guru-dharsan-git/gurulearn/blob/main/CONTRIBUTING.md#versions).

**When to use something else:** for the last fraction of a percent in a competition, use [AutoGluon](https://github.com/autogluon/autogluon) with a long time limit. For tables that don't fit in memory, use Spark or a database. For new neural network designs, use PyTorch directly.

## Pick a tool by what you have

| You have | You want | Use |
|---|---|---|
| A table (CSV, Excel, SQL ...) | Predict a column | `gl.auto(data, target=...)` or [`MLModelAnalysis`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/tabular.md) |
| Any table | Find leaks, IDs, typos and drift | [`gl.check(data, target=...)`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/data-checkup.md) |
| A text column | Sort text into labels | [`TextClassifier`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/text.md) |
| Numbers over time | Forecast the next days or months | [`Forecaster`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/forecast.md) |
| A table without labels | Find unusual rows (fraud, faults) | [`AnomalyDetector`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/anomaly.md) |
| Invoices, receipts, statements, forms | Fields in Excel or JSON | [`gl.extract`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/extract.md) |
| PDFs, Word files, web pages | Ask questions about them | [`QAAgent`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/qa.md) |
| Folders of images | Classify images | [`ImageClassifier`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/images.md) |
| Folders of audio clips | Classify sounds | [`AudioRecognition`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/audio.md) |
| Noisy scans or photos | Clean them up | [`ImageEnhancer`](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/enhance.md) |

Also included: [train your own character OCR](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/ocr.md) and [guided chat flows](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/models/flowbot.md).

## Stop bad data in CI

```bash
gurulearn check data/train.csv --target churn --min-score 70
```

The command exits with 1 when the data has problems, so any CI system can use it. On GitHub:

```yaml
- uses: guru-dharsan-git/gurulearn@v7.0.0
  with:
    files: data/train.csv
    target: churn
```

In a test or a pipeline:

```python
gl.check(df, target="churn").raise_if_bad(min_score=70)
```

More, including the pre-commit hook: [docs/ci.md](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/ci.md).

## Use it from an AI assistant

```bash
pip install "gurulearn[mcp]"
claude mcp add gurulearn -- gurulearn mcp --root /path/to/data
```

Then ask, for example, "check churn.csv for problems, then train a model that predicts Churn". The assistant can read files only inside that folder. Setup for other assistants: [docs/ai-assistants.md](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/ai-assistants.md).

## Read documents offline

```python
inv = gl.extract("invoices/", fields=["vendor", "invoice_date", "total", "GSTIN"])
inv.to_excel("invoices.xlsx")    # one row per document, unsure cells highlighted
```

Works on PDFs, scans, phone photos and Word files. Each value must be printed in the document, totals are checked against each other, and unsure fields are marked for review. On 20 generated sample scans, 99% of fields were exactly right without any language model. For free-form fields it can use a local model through [Ollama](https://ollama.com). See [docs/extract.md](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/extract.md).

## Text, forecasts and anomalies

```python
clf = gl.TextClassifier().fit(tickets, target="category", text="message")
clf.predict(["I was charged twice"])

fc = gl.Forecaster(horizon=14).fit(sales, target="units_sold", date="date", id_column="store")
fc.predict()                     # 14 days per store, with 80% and 95% ranges

det = gl.AnomalyDetector(contamination=0.01).fit(transactions)
det.explain(transactions)        # which columns make each row unusual
```

## Share a model

```python
model.serve()                    # a web app in your browser
model.serve("fastapi")           # a JSON API
model.export_app("my_app/")      # app, model, requirements.txt and Dockerfile
```

From the command line, without Python:

```bash
gurulearn train sales.csv --target revenue -o model.joblib --report report.html
gurulearn predict model.joblib new_sales.csv -o predictions.csv
```

## How accurate is it?

On 12 public tables with 30 seconds per training, `gl.auto` is about as accurate as two well-known AutoML libraries:

| | gurulearn | FLAML | AutoGluon | Random forest |
|---|---|---|---|---|
| Mean score (accuracy or R²) | 0.845 | 0.842 | 0.843 | 0.834 |
| Mean training time | 21 s | 31 s | 14 s | 3 s |

The first three are too close to call. The [full table, method and limits](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/benchmarks.md) are in the docs, with a script to run it yourself.

## Install what you need

| Command | Adds |
|---|---|
| `pip install gurulearn` | tables, text, forecasts, anomalies, data checks |
| `pip install "gurulearn[extract]"` | invoices, receipts and scans to Excel or JSON |
| `pip install "gurulearn[mcp]"` | tools for AI assistants |
| `pip install "gurulearn[data]"` | Excel, Parquet and SQL databases |
| `pip install "gurulearn[app]"` | web apps (Gradio, FastAPI) |
| `pip install "gurulearn[agent,docs]"` | questions about your documents (LangChain) |
| `pip install "gurulearn[vision]"` | images (PyTorch) |
| `pip install "gurulearn[audio]"` | audio (TensorFlow) |
| `pip install "gurulearn[explain]"` | SHAP explanations |
| `pip install "gurulearn[ml-extra]"` | XGBoost and LightGBM, tried automatically |
| `pip install "gurulearn[full]"` | everything |

NVIDIA, AMD (ROCm), Apple and Intel GPUs are picked up automatically: [docs/gpu.md](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/gpu.md).

## Learn more

- [Getting started](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/getting-started.md) and [recipes by field](https://github.com/guru-dharsan-git/gurulearn/blob/main/docs/by-field.md), from healthcare to agriculture
- Runnable [examples](https://github.com/guru-dharsan-git/gurulearn/tree/main/examples) with built-in data, and [notebooks](https://github.com/guru-dharsan-git/gurulearn/tree/main/notebooks) you can open in Colab
- [Changelog](https://github.com/guru-dharsan-git/gurulearn/blob/main/CHANGELOG.md)

## Contribute

Bug reports and ideas are welcome in [issues](https://github.com/guru-dharsan-git/gurulearn/issues). [CONTRIBUTING.md](https://github.com/guru-dharsan-git/gurulearn/blob/main/CONTRIBUTING.md) lists good first contributions. If gurulearn saved you from a leaked column, a star helps others find it.

MIT License, [Guru Dharsan T](https://github.com/guru-dharsan-git)
