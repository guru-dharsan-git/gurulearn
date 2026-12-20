"""
AnomalyDetector - find unusual rows in a table, no labels needed.

Fraudulent transactions, faulty sensor readings, billing errors, odd lab
results, network intrusions, data-entry mistakes ...

    >>> det = AnomalyDetector(contamination=0.02).fit("transactions.csv")
    >>> flagged = det.predict(new_rows)          # adds is_anomaly + anomaly_score
    >>> det.evaluate(labelled_df, target="is_fraud")   # if you have labels
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from .base import FORMAT_KEY, TYPE_KEY, GuruModel, hybridmethod


class AnomalyDetector(GuruModel):
    """Unsupervised anomaly / outlier detection for tabular data.

    Args:
        method: ``"isolation_forest"`` (default, robust and fast),
            ``"lof"`` (local outlier factor), ``"one_class_svm"``, or any
            scikit-learn outlier detector with ``fit`` and
            ``decision_function``.
        contamination: Expected share of anomalies (default ``0.02`` = 2%), or
            ``"auto"``.
        drop_columns: Columns to ignore, such as ids.
        verbose: Print progress.
    """

    gurulearn_type = "anomaly"

    def __init__(self, method: str | Any = "isolation_forest", contamination: float | str = 0.02,
                 drop_columns: list[str] | None = None, random_state: int = 42,
                 verbose: bool = True):
        self.method = method
        self.contamination = contamination
        self.drop_columns = list(drop_columns or [])
        self.random_state = random_state
        self.verbose = verbose
        self.pipeline: Pipeline | None = None
        self._helper = None
        self._feature_columns: list[str] = []
        self._threshold: float = 0.0
        self._schema: list[dict[str, Any]] = []

    @property
    def is_fitted(self) -> bool:
        return self.pipeline is not None

    def _estimator(self):
        c = self.contamination
        if not isinstance(self.method, str):
            return clone(self.method)
        if self.method == "isolation_forest":
            return IsolationForest(n_estimators=300, contamination=c, random_state=self.random_state)
        if self.method == "lof":
            return LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=c)
        if self.method == "one_class_svm":
            nu = 0.05 if c == "auto" else float(c)
            return OneClassSVM(nu=nu, gamma="scale")
        raise ValueError("method must be 'isolation_forest', 'lof', 'one_class_svm' or an estimator")

    def _frame(self, data: Any) -> pd.DataFrame:
        from .io import read

        df = read(data) if not isinstance(data, dict) else pd.DataFrame([data])
        return df

    def fit(self, data: Any, target: str | None = None, **kwargs: Any) -> "AnomalyDetector":
        """Learn what normal rows look like.

        ``target`` is optional: if you have a label column (e.g. known
        fraud), it is excluded from the features and used to report
        precision / recall.
        """
        from .Machine_Learning import MLModelAnalysis

        df = self._frame(data)
        y = None
        if target is not None:
            y = df[target]
            df = df.drop(columns=[target])
        df = df.drop(columns=[c for c in self.drop_columns if c in df.columns])
        self._helper = MLModelAnalysis(verbose=False)
        date_cols = self._helper._find_date_columns(df, None)
        self._helper._date_columns = date_cols
        df = self._helper._engineer_date_features(df, None, date_cols) if date_cols else df
        self._helper._text_columns = self._helper._find_text_columns(df)
        self._feature_columns = list(df.columns)
        self._helper._feature_columns = self._feature_columns
        self._schema = self._helper._build_schema(df)

        self.pipeline = Pipeline([("preprocessor", self._helper._create_preprocessor(df)),
                                  ("model", self._estimator())])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline.fit(df)
        scores = self._raw_scores(df)
        if self.contamination == "auto":
            # decision_function < 0 means "outlier" for scikit-learn detectors
            self._threshold = 0.0
        else:
            self._threshold = float(np.quantile(scores, 1 - float(self.contamination)))
        flagged = int((scores > self._threshold).sum())
        if self.verbose:
            print(f"Trained on {len(df)} rows, {len(self._feature_columns)} columns; "
                  f"{flagged} ({flagged / max(1, len(df)):.1%}) look unusual.")
        self.metrics = self.evaluate(data, target) if y is not None else {}
        return self

    def _raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = more unusual."""
        model = self.pipeline.named_steps["model"]
        Xt = self.pipeline.named_steps["preprocessor"].transform(X)
        return -np.asarray(model.decision_function(Xt), dtype=float)

    def _align(self, data: Any) -> pd.DataFrame:
        df = self._frame(data)
        h = self._helper
        if h._date_columns:
            df = h._engineer_date_features(df, None, h._date_columns)
        for col in self._feature_columns:
            if col not in df.columns:
                df[col] = np.nan
        return df[self._feature_columns]

    def score(self, data: Any) -> np.ndarray:
        """Anomaly score per row (higher = more unusual; > 0 means flagged)."""
        if self.pipeline is None:
            raise ValueError("Fit or load the detector first.")
        return self._raw_scores(self._align(data)) - self._threshold

    def predict(self, data: Any) -> pd.DataFrame:
        """Return the rows with ``anomaly_score`` and ``is_anomaly`` columns added."""
        df = self._frame(data)
        scores = self.score(df)
        out = df.copy()
        out["anomaly_score"] = scores
        out["is_anomaly"] = scores > 0
        return out

    def top_anomalies(self, data: Any, n: int = 20) -> pd.DataFrame:
        """The ``n`` most unusual rows, most unusual first."""
        return self.predict(data).sort_values("anomaly_score", ascending=False).head(n)

    def evaluate(self, data: Any, target: str | None = None) -> dict[str, Any]:
        """Precision / recall / F1 against a known label column (1/True = anomaly)."""
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

        if target is None:
            raise ValueError("evaluate() needs target='<label column>' with known anomalies")
        df = self._frame(data)
        y_raw = df[target]
        if pd.api.types.is_bool_dtype(y_raw) or pd.api.types.is_numeric_dtype(y_raw):
            y = y_raw.astype(float).fillna(0).to_numpy() > 0
        else:
            y = y_raw.astype(str).str.lower().isin(["1", "true", "yes", "fraud", "anomaly", "outlier"]).to_numpy()
        scores = self.score(df.drop(columns=[target]))
        pred = scores > 0
        out = {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "flagged": int(pred.sum()),
            "actual": int(y.sum()),
        }
        if 0 < y.sum() < len(y):
            out["roc_auc"] = float(roc_auc_score(y, scores))
        return out

    def explain(self, data: Any, n: int = 10) -> pd.DataFrame:
        """For the most unusual rows, which columns are furthest from normal (robust z-score)."""
        df = self._align(data)
        top = self.top_anomalies(data, n)
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        med = df[numeric].median()
        mad = (df[numeric] - med).abs().median().replace(0, np.nan)
        rows = []
        for idx in top.index:
            z = ((df.loc[idx, numeric] - med) / (1.4826 * mad)).abs().dropna().sort_values(ascending=False)
            rows.append({"row": idx, "anomaly_score": float(top.loc[idx, "anomaly_score"]),
                         "unusual_columns": ", ".join(f"{c} ({df.loc[idx, c]})" for c in z.index[:3])})
        return pd.DataFrame(rows)

    def input_schema(self) -> list[dict[str, Any]]:
        return self._schema

    def summary(self) -> dict[str, Any]:
        return {"type": self.gurulearn_type,
                "method": self.method if isinstance(self.method, str) else type(self.method).__name__,
                "contamination": self.contamination, "features": self._feature_columns,
                "metrics": getattr(self, "metrics", {})}

    def save(self, path: str | Path) -> Path:
        if self.pipeline is None:
            raise ValueError("Nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({TYPE_KEY: self.gurulearn_type, FORMAT_KEY: 1,
                     "state": dict(self.__dict__)}, path)
        if self.verbose:
            print(f"Model saved to {path}")
        return path

    @hybridmethod
    def load(cls, path: str | Path) -> "AnomalyDetector":  # type: ignore[misc]
        data = joblib.load(path)
        if data.get(TYPE_KEY) != "anomaly":
            raise ValueError(f"{path} is not an AnomalyDetector file")
        obj = cls.__new__(cls)
        obj.__dict__.update(data["state"])
        obj.verbose = False
        return obj
