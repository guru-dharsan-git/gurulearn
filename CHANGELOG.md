# Changelog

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
