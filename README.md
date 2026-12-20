<p align="center">
  <img src="https://img.shields.io/pypi/v/gurulearn.svg" alt="PyPI">
  <img src="https://img.shields.io/badge/python-3.9+-green.svg" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-orange.svg" alt="License">
  <img src="https://img.shields.io/badge/typed-yes-brightgreen.svg" alt="Typed">
</p>

# Gurulearn

> **Machine learning for every field, in a few lines.** Tables, text, time series, images, audio and documents, with one simple API, explanations, reports and a web app for every model. **New in 6.3:** pull any field out of invoices, receipts, bank statements and scans with `gl.extract`, fully offline.

Healthcare, finance, education, retail, agriculture, manufacturing, research: if you have a spreadsheet, a folder of images or a pile of PDFs, gurulearn gets you from data to a working, explainable model you can share.

```python
import gurulearn as gl

gl.check("patients.xlsx", target="readmitted")         # 🩺 find data problems first (leaks, IDs, typos ...)
model = gl.auto("patients.xlsx", target="readmitted")  # picks and trains the right model
model.evaluate()                                        # accuracy, recall, F1 ... or MAE, R²
model.explain()                                         # which columns drive the predictions
model.report("report.html")                             # a shareable HTML report
model.serve()                                           # a web app in your browser
model.save("model.joblib");  model = gl.load("model.joblib")
```

---

## 📦 Installation

```bash
pip install gurulearn              # Tables, text, forecasting, anomaly detection
pip install gurulearn[vision]      # + image classification (PyTorch)
pip install gurulearn[audio]       # + audio classification (TensorFlow)
pip install gurulearn[agent]       # + chat with your documents (LangChain)
pip install gurulearn[extract]     # + document extraction: invoices, receipts, scans -> Excel/JSON
pip install gurulearn[docs]        # + read PDF and Word files
pip install gurulearn[medical]     # + image enhancement (OpenCV)
pip install gurulearn[ocr]         # + CTC-based character OCR
pip install gurulearn[app]         # + one-command web apps (Gradio / FastAPI)
pip install gurulearn[explain]     # + SHAP explanations
pip install gurulearn[data]        # + Excel, Parquet and SQL databases
pip install gurulearn[full]        # Everything
```

**GPUs:** NVIDIA (CUDA), **AMD (ROCm)**, Apple Silicon (MPS) and Intel (XPU) are picked up automatically. For an AMD card install the ROCm build of PyTorch first, then gurulearn:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
pip install gurulearn[vision]
```

```python
gl.gpu_info()                                  # shows backend (rocm / cuda / mps / cpu) and your GPUs
clf = gl.ImageClassifier()                     # device="auto": uses the AMD GPU when present
clf = gl.ImageClassifier(device="rocm")        # or "amd", "gpu", "cuda:1", "cpu"
```

Set `GURULEARN_DEVICE=cpu` (or `rocm`, `cuda:1` ...) to override the choice everywhere. The audio model uses TensorFlow: install `tensorflow-rocm` for AMD GPUs. Consumer Radeon cards that ROCm doesn't list officially often work with `HSA_OVERRIDE_GFX_VERSION=11.0.0` (RDNA3) or `10.3.0` (RDNA2).

---

## 🧭 Pick a tool by what you have

| You have | You want | Use |
|---|---|---|
| A table (CSV, Excel, SQL ...) | Predict a column (yes/no, category, number) | `MLModelAnalysis` |
| A text column | Sort text into labels (sentiment, tickets, notes) | `TextClassifier` |
| Numbers over time | Forecast the next days / weeks / months | `Forecaster` |
| A table, no labels | Find unusual rows (fraud, faults, errors) | `AnomalyDetector` |
| Folders of images | Classify images | `ImageClassifier` |
| Folders of audio clips | Classify sounds | `AudioRecognition` |
| PDFs, Word files, web pages | Ask questions about them | `QAAgent` |
| Invoices, receipts, bank statements, resumes, forms (PDF, scan or photo) | Pull fields into Excel / JSON | `gl.extract` |
| Noisy scans or photos | Clean them up | `ImageEnhancer` |
| Not sure | Let gurulearn decide | `gl.auto(data, target=...)` |
| Any table, before training | Find leaks, ID columns, typos and other data problems | `gl.check(data, target=...)` |

Every model has the same methods: **`fit` · `predict` · `evaluate` · `save` · `load`**, plus `explain`, `report`, `serve` and `export_app` where they make sense. The older method names (`train_and_evaluate`, `train`, `audiotrain`, `load_model`) still work.

## 🌍 Examples by field

Runnable, offline examples with built-in sample data are in [`examples/`](examples) and Colab notebooks in [`notebooks/`](notebooks):

| Field | Examples |
|---|---|
| 🏥 Healthcare | heart disease risk (tuned for recall), triage-note routing, ward admissions forecast, breast-cancer (real data) |
| 💰 Finance | loan default on imbalanced data, card fraud detection without labels |
| 🎓 Education | student performance and what drives it |
| 🛒 Retail & business | demand forecasting per store, review sentiment, customer churn |
| 💬 Customer service | automatic ticket routing |
| 🌾 Agriculture | crop yield prediction |
| 🏭 Manufacturing | predictive maintenance from sensor readings |
| ⚡ Energy | hourly load forecasting |
| 🔬 Research | model comparison with cross-validation |
| 📄 Any | chat with your PDFs, image classification, image clean-up |

```python
from gurulearn import datasets
datasets.list_datasets()                 # 16 ready-made datasets across fields
df = datasets.load("loan_default")
```

---

## 📄 Document intelligence: any field from any document

Copying numbers out of invoices, receipts, bank statements, resumes and claim forms by hand is still a full-time job in most offices. `gl.extract` does it locally: digital PDFs, scanned PDFs, phone photos, Word or text files.

```python
inv = gl.extract("invoices/", fields=["vendor", "invoice_date", "total", "GSTIN"])
inv.to_excel("invoices.xlsx")         # one row per invoice, unsure cells highlighted, a 'review' sheet

r = gl.extract("bill.jpg", template="gst_invoice")
print(r)
# bill.jpg  (gst_invoice, OCR, qwen3:4b-instruct-2507-q4_K_M)
#   vendor          Sharma Traders Pvt Ltd     99%  rules+llm
#   vendor_gstin    33ABCPS1234K1Z5           99%  rules+llm
#   invoice_date    2026-03-05                 99%  rules+llm
#   total           5369.0                     97%  rules+llm
#   [line_items: 2 rows]
#   check ✓ subtotal + tax = total: 4,550.00 + 819.00 vs 5,369.00
r.line_items                           # the item table as a DataFrame

gl.extract("cv.pdf", fields={"notice_period": "How soon the candidate can join"})
gl.DocumentAgent().ask("lease.pdf", "What is the security deposit?")
```

* **Accurate on scans:** a small CPU OCR model (RapidOCR, PP-OCR) with deskewing, layout-aware label matching that tolerates OCR slips, GSTIN checksum repair, and a second, stronger pass on weak fields.
* **Never makes up values:** every value must be printed in the document, totals must add up (subtotal + tax = total, CGST + SGST = tax, line items, running bank balances), and each field gets a confidence score and a review flag.
* **Any field:** about 80 business fields know their usual labels. Anything else is read by a local LLM, by default [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0, runs on an 8 GB laptop CPU) through [Ollama](https://ollama.com): `ollama pull qwen3:4b-instruct-2507-q4_K_M`. Without Ollama, the rules alone still work.
* **Templates:** `invoice`, `gst_invoice`, `receipt`, `bank_statement` (with transactions), `resume`, `purchase_order`, `id_card`, `medical_bill`, or auto-detected.
* **Command line:** `gurulearn extract invoices/ -o invoices.xlsx`. To try it on sample documents, run `gurulearn samples demo/` first.

On 20 sample scans (tilted, blurred, JPEG-compressed), 99% of fields are exactly right with no LLM at all. See [docs/extract.md](docs/extract.md).

---

## 🩺 Data Doctor: check your data before you train

Most models that fail in real use were broken by their data, not the algorithm: a column that secretly contains the answer (target leakage), an ID column the model memorises, duplicated rows that leak into the test split, numbers stored as text, `?` or `-999` used for "unknown". `gl.check` finds all of these in one call, explains each in plain words, scores your data and fixes the safe ones.

```python
checkup = gl.check("patients.csv", target="readmitted")
print(checkup)
# Data checkup: 1,020 rows x 11 columns, target 'readmitted' (classification)
# Health score: 15/100 (grade F)  2 critical  7 warning  3 info
# ✖ CRITICAL Column(s) predict 'readmitted' almost perfectly on their own ... [discharge_code]
# ! WARNING  'patient_id' looks like an ID (a different value on every row).
# ! WARNING  Numbers are stored as text (commas, currency signs ...) [income]
# ...
clean = checkup.fix()                    # drops leaks/IDs/duplicates, converts text numbers & dates, merges 'Yes'/'yes '
checkup.report("data_checkup.html")      # shareable HTML report
model = gl.auto(clean, target="readmitted")

gl.check(train_df, target="y", test=new_df)   # + distribution shift, unseen categories, train/test overlap
```

| Check | What it catches |
|---|---|
| Target leakage | columns that predict the target almost perfectly on their own, exact copies and relabels of the target |
| Train/test problems | rows in both sets, missing columns, distribution shift (KS test), unseen categories |
| Columns | IDs, constant and empty columns, near-copies, numbers and dates stored as text, `?`/`NA`/`-` placeholders, `-999`/`9999` codes, `Yes` vs `yes `, free text, huge categoricals |
| Rows | duplicates, identical rows with different labels, too few rows, more columns than rows |
| Target | missing labels, one-example classes, imbalance, skewed numbers |

---

## 📥 Load data from anywhere

```python
df = gl.read("sales.xlsx", sheet_name="2024")
df = gl.read("records.parquet")                       # also CSV, TSV, JSON, JSONL, Feather, SPSS, Stata, SAS ...
df = gl.read("sqlite:///clinic.db", query="SELECT * FROM visits")
df = gl.read("postgresql://user:pw@host/db", table="orders")   # needs SQLAlchemy
docs = gl.load_documents("policies/")                 # PDFs, Word, text, HTML -> text chunks
```

Every `fit` accepts a DataFrame or anything `gl.read` understands.

---

## 📊 MLModelAnalysis — AutoML for tables

```python
from gurulearn import MLModelAnalysis

model = MLModelAnalysis(
    metric="recall",              # what "best" means: accuracy, f1, recall, precision, roc_auc,
                                  # r2, mae, rmse, mape, any sklearn scorer, or your own function
    class_weight="balanced",      # don't ignore rare classes (fraud, disease, churn)
    models=["random_forest", "gradient_boosting"],  # limit the search, or pass your own estimator
)
model.fit("patients.csv", target="outcome", drop_columns=["patient_id"])

model.evaluate()                  # on the held-out split, or model.evaluate(new_df)
model.predict({"age": 64, "bp": 150, "notes": "chest pain on exertion"})
model.predict_proba(new_df)
model.explain()                   # permutation importance, or SHAP when installed
model.explain_prediction(row)     # why this one prediction (SHAP)
```

* Free-text columns (doctor notes, descriptions, comments) are detected and turned into TF-IDF features automatically.
* Date columns become year / month / weekday features.
* Bring any scikit-learn compatible model: `MLModelAnalysis(models={"xgb": XGBClassifier(), "cat": CatBoostClassifier()})` or `model.add_model("my_model", estimator)`.
* Use your own preprocessing: `MLModelAnalysis(preprocessor=my_column_transformer)`.

---

## 📝 TextClassifier

```python
from gurulearn import TextClassifier

clf = TextClassifier().fit(df, target="category", text="message")   # or .fit(texts, labels=labels)
clf.predict(["I was charged twice", "the app keeps crashing"])
clf.predict_proba(["where is my order?"])
clf.top_words()                       # the words that signal each label
```

Fast TF-IDF models by default (no extra installs, handles typos and any language). For semantic embeddings: `TextClassifier(embeddings="sentence-transformers/all-MiniLM-L6-v2")` (`pip install sentence-transformers`).

---

## 📈 Forecaster

```python
from gurulearn import Forecaster

fc = Forecaster(horizon=14).fit(sales, target="units_sold", date="date", id_column="store")
fc.predict()          # next 14 days per store, with 80% and 95% ranges
fc.evaluate()         # back-test error on the most recent data (MAE, RMSE, MAPE)
fc.plot(series="chennai")
```

Detects the frequency (hourly, daily, weekly, monthly ...) and seasonality, compares ridge, random forest, gradient boosting and seasonal-naive models on a back-test, and keeps the best. No extra dependencies.

---

## 🚨 AnomalyDetector

```python
from gurulearn import AnomalyDetector

det = AnomalyDetector(contamination=0.01).fit(transactions)   # no labels needed
det.predict(new_rows)                 # adds anomaly_score and is_anomaly
det.top_anomalies(transactions, n=20)
det.explain(transactions)             # which columns make each row unusual
det.evaluate(labelled, target="is_fraud")   # precision / recall if you have labels
```

Methods: `"isolation_forest"` (default), `"lof"`, `"one_class_svm"`, or any scikit-learn outlier detector.

---

## 🚀 Share your model

```python
model.report("report.html")           # self-contained HTML: metrics, model comparison, drivers
model.serve()                         # Gradio web UI (pip install gurulearn[app])
model.serve("fastapi", port=8000)     # JSON API: POST /predict
model.export_app("my_app/")           # app.py + model + requirements.txt + Dockerfile
gl.serve(agent)                       # chat UI for a QAAgent
```

The exported folder runs on Hugging Face Spaces, Render, Railway, a VM, or anywhere Docker runs.

---

## 🖼️ ImageClassifier

PyTorch-based image classification with 9 model architectures.

### Data Loading Options

```python
from gurulearn import ImageClassifier

clf = ImageClassifier()

# Option 1: From directory structure (data/train/{class_name}/*.jpg)
model, history = clf.train(train_dir="data/train", test_dir="data/test")

# Option 2: From CSV file
model, history = clf.train(
    csv_file="data.csv",
    img_column="image_path",
    label_column="class"
)
```

### Training Parameters

```python
model, history = clf.train(
    train_dir="data/train",
    epochs=20,
    batch_size=32,
    model_name="resnet50",     # See models below
    finetune=True,             # Finetune all layers
    learning_rate=0.001,
    use_amp=True,              # Mixed precision (GPU)
    save_path="model.pth"
)
```

### Any backbone, your own network, imbalanced data

```python
clf = ImageClassifier().fit("data/train", model_name="resnet18")      # any torchvision model
clf = ImageClassifier().fit("data/train", model_name="timm:convnext_nano")  # timm / Hugging Face Hub
clf = ImageClassifier().fit(df, target="label", image_column="path",
                            class_weight="balanced", patience=3, image_size=256)
clf.train(train_dir="data/train", model=my_nn_module)                 # your own nn.Module
clf.evaluate("data/test")                                             # accuracy, F1, per-class report
clf = ImageClassifier.load("model.pth")                               # ready to predict
clf.predict(["a.jpg", "b.jpg"])                                       # paths, PIL images or arrays
```

### Available Models

| Model | Best For | Parameters |
|-------|----------|------------|
| `simple_cnn` | Small datasets (<1K) | 3M |
| `vgg16` | General purpose | 138M |
| `resnet50` | Large datasets | 25M |
| `mobilenet` | Mobile deployment | 3.5M |
| `inceptionv3` | Fine-grained | 23M |
| `densenet` | Feature reuse | 8M |
| `efficientnet` | Accuracy/size balance | 5M |
| `convnext` | Modern CNN | 28M |
| `vit` | Vision Transformer | 86M |

### Prediction

```python
# Load saved model
clf.load("model.pth", model_name="resnet50")

# Single image prediction
result = clf.predict("image.jpg", top_k=3)
print(result.class_name)       # "cat"
print(result.probability)      # 0.95
print(result.top_k)            # [("cat", 0.95), ("dog", 0.03), ...]

# From PIL Image
from PIL import Image
result = clf.predict(image=Image.open("image.jpg"))

# Export for production
clf.export_onnx("model.onnx")
```

---

## 🎵 AudioRecognition

TensorFlow/Keras CNN-LSTM for audio classification.

### Data Loading

```python
from gurulearn import AudioRecognition

audio = AudioRecognition(sample_rate=16000, n_mfcc=20)

# From directory structure (data/{class_name}/*.wav)
# Supports: .wav, .mp3, .flac, .ogg, .m4a
history = audio.audiotrain(
    data_path="data/audio",
    epochs=50,
    batch_size=32,
    augment=True,              # Time stretch, pitch shift, noise
    model_dir="models"
)
```

### Training Output

- `models/audio_recognition_model.keras` - Trained model
- `models/label_mapping.json` - Class labels
- `models/confusion_matrix.png` - Evaluation plot
- `models/training_history.png` - Loss/accuracy curves

### Prediction

```python
# Single file
result = audio.predict("sample.wav", model_dir="models")
print(result.label)            # "speech"
print(result.confidence)       # 0.92
print(result.all_probabilities)  # [0.92, 0.05, 0.03]

# Batch prediction
results = audio.predict_batch(
    ["file1.wav", "file2.wav"], 
    model_dir="models"
)
```

---

## 📊 MLModelAnalysis (classic API)

The original method names keep working.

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

---

## 💬 FlowBot

Guided conversation flows with real-time data filtering.

### Data Loading

```python
from gurulearn import FlowBot
import pandas as pd

# From DataFrame
bot = FlowBot(pd.read_csv("hotels.csv"), data_dir="user_sessions")

# From list of dicts
bot = FlowBot([
    {"city": "Paris", "price": "$$$", "name": "Le Grand"},
    {"city": "Tokyo", "price": "$$", "name": "Sakura Inn"}
])
```

### Building Flows

```python
# Add filter steps
bot.add("city", "Select destination:", required=True)
bot.add("price", "Choose budget:")

# Define output columns
bot.finish("name", "price")

# Validate flow
errors = bot.validate()
```

### Processing & Prediction

```python
# Process user input (maintains session state)
response = bot.process("user123", "Paris")

# Response structure
{
    "message": "Choose budget:",
    "suggestions": ["$$$", "$$"],
    "completed": False
}

# Final response
{
    "completed": True,
    "results": [{"name": "Le Grand", "price": "$$$"}],
    "message": "Found 1 matching options"
}

# Async support
response = await bot.aprocess("user123", "Paris")

# Export history
history_df = bot.export_history("user123", format="dataframe")
```

---

## 🤖 QAAgent

Ask questions about your documents and tables (retrieval-augmented generation). Runs fully locally with Ollama by default; switch to any hosted model with one argument.

### Chat with PDFs, Word files and folders

```python
from gurulearn import QAAgent

agent = QAAgent.from_files("policies/")          # PDF, .docx, .txt, .md, .html, .csv, .xlsx
agent.ask("How many sick days do employees get?")

# Any LLM / embeddings provider:  "provider:model"
agent = QAAgent.from_files(
    "contracts/",
    llm="openai:gpt-4o-mini",                    # or "anthropic:...", "google:gemini-2.0-flash",
                                                 # "groq:...", "ollama:qwen2.5", a LangChain model
    embeddings="hf:sentence-transformers/all-MiniLM-L6-v2",  # free, runs locally
)
agent.add_files("new_contract.pdf")
```

### Data Loading

```python
from gurulearn import QAAgent
import pandas as pd

# From DataFrame
agent = QAAgent(
    data=pd.read_csv("docs.csv"),
    page_content_fields=["title", "content"],
    metadata_fields=["category", "date"],
    llm_model="llama3.2",
    embedding_model="mxbai-embed-large",
    db_location="./vector_db"
)

# From list of dicts
agent = QAAgent(
    data=[{"title": "Policy", "content": "..."}],
    page_content_fields="content"
)

# Load existing index (no data needed)
agent = QAAgent(db_location="./existing_db")
```

### Querying

```python
# Simple query
answer = agent.query("What is the refund policy?")

# With source documents
result = agent.query("What is the refund policy?", return_sources=True)
print(result["answer"])
print(result["sources"])

# Direct similarity search (no LLM)
docs = agent.similarity_search("refund", k=5)

# Interactive mode
agent.interactive_mode()

# Add more documents
agent.add_documents(new_df, "content", ["category"])
```

---

## ✨ ImageEnhancer

```python
from gurulearn import ImageEnhancer

ImageEnhancer.presets()   # ct, xray, mri, ultrasound, microscopy, document, photo, low_light, satellite
clean = ImageEnhancer("xray").enhance("chest.png")          # numpy array
ImageEnhancer("document").process_batch("scans/", "clean/", compare=True)
custom = ImageEnhancer(steps=["grayscale", ("nlm", {"strength": 5}), ("clahe", {"clip_limit": 3})])
```

---

## 🏥 CTScanProcessor

Medical image enhancement with quality metrics.

### Processing

```python
from gurulearn import CTScanProcessor

processor = CTScanProcessor(
    kernel_size=5,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
)

# Single image - supports .jpg, .png, .dcm, .nii
result = processor.process_ct_scan(
    "scan.jpg",
    output_folder="output/",
    compare=True               # Save side-by-side comparison
)

# Batch processing
results = processor.process_batch(
    input_folder="scans/",
    output_folder="processed/"
)
```

### Quality Metrics

```python
# result.metrics contains:
print(result.metrics.mse)      # Mean Squared Error
print(result.metrics.psnr)     # Peak Signal-to-Noise Ratio (dB)
print(result.metrics.snr)      # Signal-to-Noise Ratio (dB)
print(result.metrics.detail_preservation)  # Percentage
```

### Individual Operations

```python
import numpy as np

# Apply individual filters
sharpened = processor.sharpen(image)
denoised = processor.median_denoise(image)
enhanced = processor.enhance_contrast(image)
bilateral = processor.bilateral_denoise(image)

# Compare quality
metrics = processor.evaluate_quality(original, processed)
```

---

## 🔤 OCR Module

Character-level OCR with VGG-BiLSTM + CTC decoding. Auto-discovers classes from `data.yaml` — works with any character set.(YOLO DATASET FORMAT)

### Installation

```bash
pip install gurulearn[ocr]
```

### Quick Inference

```python
from gurulearn.ocr import OCRPredictor

# Load model — NO dataset needed, everything is in the .guruocr file
predictor = OCRPredictor("best_model.guruocr")

result = predictor.predict("image.jpg")
print(result.text)          # "ASDF"
print(result.confidence)    # 0.97

# Batch prediction
results = predictor.predict_batch(["img1.jpg", "img2.jpg"])

# Visualize with overlay
predictor.visualize("image.jpg", save_path="output.png")
```

### Training

```python
from gurulearn.ocr import OCRTrainer

trainer = OCRTrainer(
    data_dir="path/to/yolo_dataset",  # Must have data.yaml + train/valid/test splits
    output_dir="output/",
    img_h=48, img_w=128,               # Model input size
    hidden=256, num_layers=3,           # Architecture config
    focus_tokens=["I", "O"],            # Optional: boost learning for confusable chars
)

history = trainer.train(
    epochs=150,
    batch_size=64,
    lr=1e-4,
    patience=5,
)

# Evaluate on test set
result = trainer.evaluate()  # accuracy, CER, loss

# Save training curves
trainer.plot_results()
```

The trainer saves a `.guruocr` file — a self-contained archive with model weights + metadata (class names, image dimensions, architecture config). This means inference never needs the original dataset.

### Dataset Utilities

```python
from gurulearn.ocr import split_datasets, merge_datasets, rebalance_splits, shuffle_augment

# Split datasets by filename keywords
result = split_datasets(
    source_dirs=["dataset_v1", "dataset_v2"],
    output_root="segregated_datasets",
    keywords={"aircraft": "aircraft", "supplier": "suppliers"},
)

# Generate synthetic augmented images with double-letter support
result = shuffle_augment(
    source_dir="segregated_datasets/aircraft",
    num_output=30000,
    doubles=5200,   # ~200 per letter for CTC double-character learning
)

# Merge multiple YOLO datasets
result = merge_datasets(source_root="segregated_datasets", output_name="merged")

# Rebalance train/valid/test split ratios
result = rebalance_splits("path/to/dataset", train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1)
```

### Automated Pipeline

Run the full workflow — split → augment → train → evaluate — in one command:

```python
from gurulearn.ocr import OCRPipeline

pipeline = OCRPipeline(
    source_dirs=["dataset_v1", "dataset_v2"],
    output_root="segregated_datasets",
    dataset_name="aircraft",
    split_keywords={"aircraft": "aircraft", "supplier": "suppliers"},
    augment_count=30000,
    doubles_count=5200,
    train_epochs=150,
)

# Everything at once
result = pipeline.run_all()

# Or step by step
pipeline.step_split()
pipeline.step_augment()
pipeline.step_merge()
pipeline.step_rebalance()
pipeline.step_train()
pipeline.step_evaluate()

# Get a predictor from the trained model
predictor = pipeline.get_predictor()
print(predictor.predict("test.jpg").text)
```

---

## ⚡ Performance

- **Lazy Loading**: ~0.001s import time
- **GPU Auto-Detection**: CUDA for PyTorch/TensorFlow
- **Mixed Precision**: Automatic FP16 on compatible GPUs
- **Batch Processing**: All modules support batch inference

---

## 📄 License

MIT License - [Guru Dharsan T](https://github.com/guru-dharsan-git)
