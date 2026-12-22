# Changelog

## 7.0.0 — Real data, real projects

### License
- gurulearn is now under the standard **MIT license**. The `LICENSE` file of earlier versions did not allow commercial use, although the README and PyPI said MIT. From this version on, companies can use it freely.

### `gl.auto` and `MLModelAnalysis` on real tables
- **Warns when a column gives away the answer.** The public Titanic table used to score 100% without a word, because its `alive` column repeats `survived`. You now get a `gl.DataLeakageWarning`, and the columns are in `model.leaky_columns_` and `model.summary()`.
- **Finishes on larger tables.** With two CPU cores, training on the Telco churn and adult income tables had not finished after 250 seconds, and California housing took 129. They now take 23, 31 and 30 seconds. Candidates are screened on a sample and only the best go through the full comparison. `time_budget=` (60 seconds by default) stops the comparison early.
- **Cleans columns by itself:** drops ID-like and empty columns and reads numbers stored as text (`"1,200"`), in training and in `predict`. What it did is in `model.cleaning_`. Turn it off with `auto_clean=False`.
- **Counts are numbers.** Whole-number targets with more than 20 distinct values (age, rooms, rings) are always regression. They used to become classification on tables with many rows.
- **The final model learns from all your rows.** The held-out 20% is used to measure it first, and `evaluate()` still reports that honest result. Before, those rows were never learned from. `refit=False` keeps the old behaviour.
- New built-in models `hist_gradient_boosting` and `extra_trees`, and a `blend` of the three best models that is used when it scores higher (`blend=False` turns it off).
- Columns with more than 50 distinct values keep the 50 most common ones and group the rest.

### Data checks for other projects
- `gurulearn check` command with exit codes, `--fail-on`, `--min-score`, `--ignore`, `--json`, `--report` and `--fix`.
- A GitHub Action (`uses: guru-dharsan-git/gurulearn@v7.0.0`) and a pre-commit hook (`gurulearn-check`).
- `checkup.raise_if_bad()` and `checkup.failures()` for tests and pipelines.
- Fixed: columns such as `paid` were taken for IDs because the name ends in "id", and `fix()` dropped them.

### Tools for AI assistants
- `gurulearn mcp` serves local tools to check data, train, predict, find unusual rows and read documents. Needs `pip install "gurulearn[mcp]"`.

### Also new
- `gurulearn train` and `gurulearn predict` commands.
- Editors and type checkers now see the types of `gl.auto`, `gl.check` and every other public name.
- Reproducible benchmarks in `benchmarks/`.

### Upgrading from 6.x
- Python 3.10 and NumPy 1.24.1 or newer are needed (forecast plots fail with NumPy 1.24.0).
- Models saved with 6.x still load.
- If you train on whole-number class codes with more than 20 classes, pass `task_type="classification"`.
- Scores and the chosen model can differ from 6.x because more models are compared. For the old behaviour, name the models: `MLModelAnalysis(models=["random_forest", ...], auto_clean=False)`.

## 6.3.0 — Document intelligence

Nothing is removed or renamed: code written for 6.0–6.2 keeps working.

### `gl.extract` and `gl.DocumentAgent`
- Pull any field out of invoices, GST invoices, receipts, bank statements, resumes, purchase orders, ID cards, medical bills and forms. Works on digital PDFs (text layer), scanned PDFs, photos, Word, HTML and text; a single file, a folder, a glob, a list, a PIL image or raw text.
- Runs locally. OCR uses RapidOCR (PP-OCR ONNX models, CPU), with Tesseract as a fallback. Pages are deskewed using the angle of the text boxes, and line spacing comes from the recogniser's line text, so words aren't split apart.
- Layout rules find values beside a label, in the next column or on the line below. Label matching is fuzzy and tolerant of OCR errors (`Inv0ice N0`), a longer label for another field wins (`Sub Total` is not `Total`), title lines are ignored (`TAX INVOICE` is not a tax amount), and vendor and customer blocks are told apart.
- Field types with OCR repair: amounts (Indian `1,23,456.50`, European `1.234,56`, `Rs.`, `₹`, `/-`, `(neg)`), dates (day-first by default, `dayfirst=False` for US), GSTIN (checksum verified and used to repair OCR slips), PAN, IFSC, e-mail, phone, URL, IDs, percent, lists and sections.
- An optional local LLM handles free-form fields: Ollama with `qwen3:4b-instruct-2507-q4_K_M` by default (Apache 2.0, about 2.5 GB, CPU), the best installed model when `model="auto"`, LM Studio, llama.cpp, any OpenAI-compatible server, or any `prompt -> str` function. Output is constrained by a JSON schema.
- Checks: every LLM value must be printed in the document. Also checked: subtotal + tax = total, CGST + SGST + IGST = tax, line items add up, opening + credits - debits = closing, running bank balances, and date order. Agreement between rules and LLM raises confidence, and failed checks lower it.
- Self-correction: weak fields are OCR'd again with stronger clean-up, then asked again with feedback.
- Tables: invoice line items (with a quantity × rate check) and bank transactions across pages.
- Results: `result["total"]`, `.fields` (value, confidence, source, page, printed text, notes), `.needs_review`, `.checks`, `.line_items`, `.transactions`, `.to_json()`, `.to_dataframe()`. `.to_excel()` highlights unsure cells, adds comments with the confidence, and includes a review sheet.
- `DocumentAgent.ask(doc, question)` answers with the supporting line and whether that line is in the document. `DocumentAgent.classify(doc)` detects the document type.
- A document that fits no template gives every printed `Label: value` pair in `result.extra`.
- One unreadable file in a batch is reported in `.errors` and does not stop the batch.
- `gurulearn.docai.make_samples()` and `gurulearn samples` write realistic test documents (clean or as noisy scans) with the correct answers.

### Other
- A new `gurulearn` command: `gurulearn extract <files> [-f fields] [-t template] [-o out.xlsx|.csv|.json]` and `gurulearn samples <folder>`.
- A new `extract` extra: `pip install "gurulearn[extract]"` (rapidocr, onnxruntime, pdfplumber, pypdfium2, openpyxl, python-docx).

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
