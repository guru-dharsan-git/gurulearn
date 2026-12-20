# Changelog

## 6.2.0 — AMD GPUs and the Data Doctor

Nothing is removed or renamed: code written for 6.0 and 6.1 keeps working.

### AMD ROCm (and every other GPU)
- New `gurulearn.device` module used by `ImageClassifier`, the OCR trainer and `OCRInference`: picks NVIDIA CUDA, **AMD ROCm**, Apple MPS, Intel XPU or CPU automatically.
- `device=` accepts `"auto"`, `"rocm"`, `"amd"`, `"hip"`, `"gpu"`, `"nvidia"`, `"cuda:1"`, `"mps"`, `"cpu"`; the `GURULEARN_DEVICE` environment variable overrides the choice everywhere.
- Mixed precision and pinned memory now also switch on for AMD GPUs; training logs name the GPU and the stack (e.g. `cuda (AMD ROCm 6.4, Radeon RX 7900 XTX)`).
- `gl.gpu_info()` reports the PyTorch and TensorFlow backends, GPUs, memory and architecture, with install hints for ROCm (`tensorflow-rocm`, `HSA_OVERRIDE_GFX_VERSION`).
- `OCRTrainer.train(device=...)`; the OCR trainer stays on CPU on Apple MPS unless asked (CTC loss support there is incomplete).
- The audio model logs whether TensorFlow sees a CUDA or ROCm GPU.

### Data Doctor: `gl.check(data, target=...)`
- Finds target leakage, train/test overlap, distribution shift, unseen categories, ID / constant / empty / redundant columns, numbers and dates stored as text, placeholder strings and sentinel numbers, inconsistent category spellings, duplicates, conflicting labels, rare classes, imbalance and skewed targets.
- Returns a `DataCheckup` with a 0–100 health score, plain-language advice, `.fix()` (safe automatic repairs), `.report()` (HTML), `.to_frame()` and notebook display.
- Needs only the core dependencies.

### Other
- `card_transactions` sample data: not every fraud is far from home any more (it was unrealistically perfect).

## 6.1.0 — usable in every field

Nothing is removed or renamed: code written for 6.0 keeps working.

### One API for every model
- Every model now has `fit`, `predict`, `evaluate`, `save` and `Model.load(path)`; `gurulearn.load(path)` opens any saved model (including files from 6.0).
- `gurulearn.auto(data, target=...)` looks at the data and trains the right model (tables, text, forecasting, anomalies, image / audio folders, document folders).
- `gurulearn.read()` loads CSV (delimiter detection), Excel, Parquet, Feather, JSON / JSONL, pickle, HDF5, XML, HTML tables, SPSS, Stata, SAS, URLs and SQL databases.
- `gurulearn.load_documents()` reads PDF, Word, text, Markdown, HTML and tables into chunks.

### MLModelAnalysis
- `metric=` chooses what "best" means (accuracy, f1, recall, precision, roc_auc, r2, mae, rmse, mape, any scikit-learn scorer or your own function).
- `class_weight="balanced"` for rare events (fraud, disease, churn), using sample weights for models without a class_weight option.
- `models=` limits the search or adds any scikit-learn compatible estimator; `add_model()`; `preprocessor=` for your own preprocessing.
- Free-text columns are detected and encoded with TF-IDF instead of one-hot.
- `evaluate()`, `predict_proba()`, `explain()` (SHAP or permutation importance on original columns), `explain_prediction()`, `feature_importance()`; `drop_columns=` in training; `verbose=False` for quiet runs.
- `predict()` accepts a list of dicts.

### ImageClassifier
- Any torchvision model name and any timm / Hugging Face Hub model (`"timm:..."`), or your own `nn.Module` (`model=`).
- `class_weight`, `augment`, `image_size`, `val_split`, `patience` (early stopping) and `pretrained` options; training from a DataFrame.
- `evaluate()`; `ImageClassifier.load(path)` returns a ready classifier; `predict()` accepts lists, PIL images and arrays.

### QAAgent
- Any LLM and embeddings provider through `"provider:model"` strings (`ollama`, `openai`, `anthropic`, `google`, `groq`, `mistral`, `cohere`, `hf`) or LangChain objects; Ollama stays the default.
- `QAAgent.from_files()` / `add_files()` for PDFs, Word files and folders; `ask()`; `rebuild=`.

### New models
- `TextClassifier`: sentiment, ticket routing, note coding ... (TF-IDF by default, sentence-transformer embeddings optional).
- `Forecaster`: one or many time series, automatic frequency / seasonality, back-tested model choice, prediction ranges.
- `AnomalyDetector`: unsupervised outlier detection with explanations and optional precision / recall.
- `ImageEnhancer`: presets for CT, X-ray, MRI, ultrasound, microscopy, documents, photos, low light and satellite images, or your own steps.

### Explain, report and share
- `model.report("report.html")`: a self-contained HTML report.
- `model.serve()` (Gradio UI or FastAPI) and `model.export_app()` (app.py, model, requirements, Dockerfile); `gurulearn.serve(agent)` gives a chat UI.

### Learn by field
- `gurulearn.datasets`: 16 sample datasets for healthcare, finance, education, retail, business, customer service, agriculture, manufacturing, energy and research.
- 18 runnable examples in `examples/`, 4 Colab notebooks in `notebooks/`, and a documentation site in `docs/`.
- New extras: `docs`, `data`, `app`, `explain`, `nlp`.

## 6.0.1 — reliability and compatibility fixes

Tested on two dependency sets:
- **oldest supported**: Python 3.10, numpy 1.24, pandas 2.0, scikit-learn 1.3, torch 2.1, torchvision 0.16, TensorFlow 2.16, librosa 0.10, albumentations 1.3, opencv 4.8
- **newest**: Python 3.13, numpy 2.5, pandas 3.1, scikit-learn 1.10, torch 2.16, torchvision 0.29, TensorFlow 2.22 / Keras 3.16, librosa 1.1, albumentations 2.0, langchain 1.7
- plus langchain 0.3 / faiss 1.9 (Python 3.11) and the core modules on Python 3.9.

### MLModelAnalysis
- Numeric columns were parsed as dates (`pd.to_datetime` accepts numbers), so every numeric feature was replaced by meaningless `*_year/_month/...` columns. Only text/datetime columns are now considered.
- `predict()` failed after training on data with date columns (engineered columns were missing). Date features are now re-created at prediction time and saved with the model.
- Data leakage: the preprocessor was fit on the full dataset before the train/test split and model selection. Splitting now happens first, and cross-validation refits preprocessing inside each fold.
- Text columns stored as pandas 3's `str` dtype were ignored; booleans were passed through unencoded.
- Works with `OneHotEncoder(sparse=...)` and `(sparse_output=...)` across scikit-learn versions.
- Rows with a missing target are dropped; classification splits are stratified; float targets with fractions are always regression.
- `train_and_evaluate` / `compare_models` also accept a DataFrame.
- Removed the global `warnings.filterwarnings("ignore")` that silenced warnings in user code.

### ImageClassifier
- "Best" weights were a shallow `state_dict().copy()` that kept changing, so the final model was the last epoch, not the best. Now a real snapshot.
- `inceptionv3` always crashed (torchvision rejects `aux_logits=False` with pretrained weights) and was fed 224px images; it now builds correctly and uses 299px.
- CSV training built separate class lists for train and validation, so labels could be mismatched. One shared class list now; relative image paths resolve against the CSV's folder.
- The validation split used training augmentations.
- `load()` rebuilt the wrong architecture (architecture was not saved). It is now saved, and older files are detected from their weights. Loading no longer downloads ImageNet weights.
- `predict()` used the random training augmentation right after `train()`, and crashed on grayscale/RGBA images.
- Confusion-matrix plot crashed when a class was missing from the validation set.
- `torch.amp.GradScaler` (torch>=2.3 only) fallback; ONNX export forces the classic exporter on torch>=2.9.

### AudioRecognition
- Test-set leakage: augmented copies of a clip were split across train and test. Files are now split before augmentation.
- Features are standardised (MFCCs were ~100x larger than chroma); statistics are saved with the model.
- `predict()` right after `audiotrain()` ignored the trained model and tried to reload from the default folder.
- `validation_split` took the last 20% of rows (a block of one class); data is shuffled first.

### FlowBot
- Numeric columns crashed the flow (`int.lower()`) and the JSON save (`int64`).
- With pandas 3, text columns were not normalised, so case-insensitive matching failed.
- The first `process(user, "")` returned "This field is required" instead of the first question.
- User ids are sanitised before being used as file names (path traversal).

### OCR
- If sequence accuracy stayed at 0% (common early in CTC training), no model was ever saved and `evaluate()` failed. Best model now ranks by accuracy then character error rate.
- The trainer kept last-epoch weights instead of the best ones after training.
- Mixed precision is used on CUDA only (on CPU it ran the LSTM/CTC in bfloat16). CTC loss runs in float32.
- Heights other than 48–63 px broke the model; any height >= 48 now works and smaller ones raise a clear error.
- `data.yaml` with block or dict-style `names` (the Ultralytics default) could not be read.
- YOLO label lines like `3.0 ...` or malformed lines crashed training/augmentation.
- `ShiftScaleRotate` (deprecated in albumentations 2) replaced with a version-aware `Affine`.
- `rebalance_splits` deleted every non-image file in the dataset folders.
- `.guruocr` files are written atomically and read without extracting to disk.
- Predictor accepts BGRA, float, 16-bit and PIL images; `plot_results` no longer switches the global matplotlib backend.

### CTScanProcessor / QAAgent
- `compare=True` without a folder silently did nothing; non-ASCII paths failed on Windows; PSNR for identical images was a fake finite number.
- QA agent: empty documents gave an `IndexError`; uses a text `PromptTemplate` for the text LLM; document ids no longer repeat after `add_documents`; numpy metadata values are converted.

### Packaging
- `__version__` (5.1.0) did not match the package version (6.0.0).
- `faiss-cpu>=1.9` (1.8 wheels break with numpy 2); `pyyaml` added to the `ocr` extra.
- `pytest` pointed at a `tests/` folder that did not exist; added a real pytest suite (`pytest`).
- Removed committed `__pycache__`, `dist/` and `egg-info/`.
- `check_dependencies()` printed wrong pip names; `ensure_dependencies()` now checks minimum versions.
