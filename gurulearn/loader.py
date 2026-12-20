"""
One-line entry points:

* ``gurulearn.load(path)`` opens any model saved by gurulearn.
* ``gurulearn.auto(data, target=...)`` looks at your data and trains the
  right kind of model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import TYPE_KEY


def load(path: str | Path, **kwargs: Any) -> Any:
    """Load any saved gurulearn model and return a ready-to-use object.

    Recognises table models, text classifiers, forecasters and anomaly
    detectors (``.joblib``), image classifiers (``.pth`` + ``.json``),
    audio models (a folder with ``audio_recognition_model.keras``) and OCR
    models (``.guruocr``).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.is_dir():
        if any((path / n).exists() for n in ("audio_recognition_model.keras",
                                             "audio_recognition_model.h5")):
            from .Audio import AudioRecognition

            return AudioRecognition.load(path)
        if (path / "index.faiss").exists():
            raise ValueError("This folder is a QAAgent index: open it with QAAgent(db_location=...)")
        raise ValueError(f"Don't know what model is stored in folder {path}")

    suffix = path.suffix.lower()
    if suffix == ".guruocr":
        from .ocr import OCRPredictor

        return OCRPredictor(path, **kwargs)
    if suffix in (".pth", ".pt"):
        from .Image_Classification import ImageClassifier

        return ImageClassifier.load(path, **kwargs)
    if suffix in (".keras", ".h5"):
        from .Audio import AudioRecognition

        return AudioRecognition.load(path.parent)

    import joblib

    data = joblib.load(path)
    kind = data.get(TYPE_KEY) if isinstance(data, dict) else None
    if kind is None and isinstance(data, dict) and "pipeline" in data and "task_type" in data:
        kind = "tabular"  # saved by gurulearn < 6.1
    if kind == "tabular":
        from .Machine_Learning import MLModelAnalysis

        return MLModelAnalysis.load(path)
    if kind == "text":
        from .text import TextClassifier

        return TextClassifier.load(path)
    if kind == "forecast":
        from .forecast import Forecaster

        return Forecaster.load(path)
    if kind == "anomaly":
        from .anomaly import AnomalyDetector

        return AnomalyDetector.load(path)
    raise ValueError(f"{path} was not saved by gurulearn (or by an unknown version)")


def _guess_task(df, target: str | None, date: str | None) -> str:
    import pandas as pd

    if target is None:
        return "anomaly"
    features = [c for c in df.columns if c != target]
    if date is not None:
        return "forecast"
    # One date column + the target (+ optional id) and nothing else -> forecasting
    from .forecast import Forecaster

    try:
        date_col = Forecaster._find_date_column(df, target)
    except ValueError:
        date_col = None
    others = [c for c in features if c != date_col]
    if date_col is not None and pd.api.types.is_numeric_dtype(df[target]) and len(others) <= 1 \
            and all(not pd.api.types.is_numeric_dtype(df[c]) for c in others):
        return "forecast"
    # Mostly a single free-text column -> text classification
    text_like = [c for c in features
                 if (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))
                 and df[c].dropna().astype(str).str.len().mean() >= 25
                 and df[c].dropna().astype(str).str.count(r"\s+").mean() >= 3]
    if len(text_like) == 1 and len(features) <= 2:
        return "text"
    return "tabular"


def auto(data: Any, target: str | None = None, task: str = "auto", **kwargs: Any) -> Any:
    """Look at the data, pick the right gurulearn model, train it and return it.

    * a folder of images in class sub-folders  -> ``ImageClassifier``
    * a folder of audio in class sub-folders   -> ``AudioRecognition``
    * a folder of PDFs / Word / text documents -> ``QAAgent`` (pass ``llm=``)
    * a table with a ``target``:
        - a date column and a numeric target   -> ``Forecaster``
        - one free-text column                 -> ``TextClassifier``
        - anything else                        -> ``MLModelAnalysis``
    * a table without a ``target``             -> ``AnomalyDetector``

    Force a choice with ``task=`` (``"tabular"``, ``"text"``, ``"forecast"``,
    ``"anomaly"``, ``"image"``, ``"audio"``, ``"documents"``). Extra
    keyword arguments go to the model's constructor or ``fit``.
    """
    from .io import detect_folder_kind, read

    def split(cls) -> tuple[dict, dict]:
        import inspect

        init_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        init = {k: v for k, v in kwargs.items() if k in init_params}
        rest = {k: v for k, v in kwargs.items() if k not in init_params}
        return init, rest

    if task == "auto" and isinstance(data, (str, Path)) and Path(str(data)).is_dir():
        kind = detect_folder_kind(data)
        task = {"image": "image", "audio": "audio", "document": "documents"}.get(kind or "", "")
        if not task:
            raise ValueError(f"Could not tell what the folder {data} contains.")

    if task == "image":
        from .Image_Classification import ImageClassifier

        init, rest = split(ImageClassifier)
        return ImageClassifier(**init).fit(data, target, **rest)
    if task == "audio":
        from .Audio import AudioRecognition

        init, rest = split(AudioRecognition)
        return AudioRecognition(**init).fit(data, **rest)
    if task == "documents":
        from .AgentQA import QAAgent

        return QAAgent.from_files(data, **kwargs)

    df = read(data)
    if task == "auto":
        task = _guess_task(df, target, kwargs.get("date"))
        print(f"gurulearn.auto: using task '{task}'")

    if task == "forecast":
        from .forecast import Forecaster

        init, rest = split(Forecaster)
        return Forecaster(**init).fit(df, target, **rest)
    if task == "text":
        from .text import TextClassifier

        init, rest = split(TextClassifier)
        return TextClassifier(**init).fit(df, target, **rest)
    if task == "anomaly":
        from .anomaly import AnomalyDetector

        init, rest = split(AnomalyDetector)
        return AnomalyDetector(**init).fit(df, target, **rest)
    if task in ("tabular", "classification", "regression"):
        from .Machine_Learning import MLModelAnalysis

        init, rest = split(MLModelAnalysis)
        if task != "tabular":
            init["task_type"] = task
        if target is None:
            raise ValueError("Tabular models need target='<column to predict>'")
        return MLModelAnalysis(**init).fit(df, target, **rest)
    raise ValueError(f"Unknown task {task!r}")


__all__ = ["load", "auto"]
