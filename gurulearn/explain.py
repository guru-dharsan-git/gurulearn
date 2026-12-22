"""
Explanations: which inputs matter, and why a single prediction was made.

Permutation importance works with any model and needs nothing extra.
SHAP is used when the ``shap`` package is installed (``pip install shap``).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd


def _has_shap() -> bool:
    import importlib.util

    return importlib.util.find_spec("shap") is not None


def _holdout_or(model, data: Any, target: str | None):
    if data is None:
        if getattr(model, "_holdout", None) is None:
            raise ValueError("Pass data= (with the target column) to explain the model.")
        X, y = model._holdout
        return X, y
    from .io import read

    df = read(data)
    target = target or model.target_name
    df = df[df[target].notna()]
    X = model._align(df.drop(columns=[target]))
    y_raw = df[target]
    if model._label_encoder is not None:
        index = {str(c): i for i, c in enumerate(model._label_encoder.classes_)}
        mask = y_raw.astype(str).isin(index).to_numpy()
        X = X[mask]
        y = np.array([index[str(v)] for v in y_raw[mask]])
    else:
        y = pd.to_numeric(y_raw).to_numpy(dtype=float)
    return X, y


def explain_tabular(model, data: Any = None, target: str | None = None, method: str = "auto",
                    top_n: int = 20, n_repeats: int = 5) -> pd.DataFrame:
    """Global importance of each original input column."""
    if model.model is None:
        raise ValueError("Train or load a model first.")
    X, y = _holdout_or(model, data, target)
    if len(X) > 2000:
        sample = np.random.RandomState(0).choice(len(X), 2000, replace=False)
        X, y = X.iloc[sample], np.asarray(y)[sample]

    if method == "shap" or (method == "auto" and _has_shap()):
        try:
            return _shap_global(model, X, top_n)
        except Exception as e:  # fall back rather than fail
            if method == "shap":
                raise
            warnings.warn(f"SHAP failed ({e}); using permutation importance instead.",
                          stacklevel=2)

    from sklearn.inspection import permutation_importance

    scoring = None
    if getattr(model, "metric", None) is not None:
        from .Machine_Learning import _resolve_scoring

        n_classes = len(model._label_encoder.classes_) if model._label_encoder is not None else 0
        try:
            scoring = _resolve_scoring(model.metric, model._task(), n_classes)
        except Exception:
            scoring = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # On the held-out rows, use the model that has not seen them
        measured = getattr(model, "_measured_model", None) if data is None else None
        result = permutation_importance(measured or model.model, X, y, n_repeats=n_repeats,
                                        random_state=0, scoring=scoring)
    df = pd.DataFrame({
        "feature": list(X.columns),
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    df.attrs["method"] = "permutation"
    return df.head(top_n)


def _transformed(model, X: pd.DataFrame) -> np.ndarray:
    Xt = model.model.named_steps["preprocessor"].transform(X)
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)


def _group_to_columns(model, values: np.ndarray) -> pd.Series:
    """Sum SHAP values of one-hot / TF-IDF pieces back onto original columns."""
    names = list(model.feature_names)
    if len(names) != values.shape[-1]:
        names = [f"feature_{i}" for i in range(values.shape[-1])]
    columns = sorted(model._feature_columns, key=len, reverse=True)
    groups = []
    for n in names:
        base = n.split(":", 1)[0] if ":" in n else n
        match = next((c for c in columns if base == c or base.startswith(f"{c}_")), base)
        groups.append(match)
    return pd.Series(values, index=groups).groupby(level=0).sum()


def _shap_explainer(model, background: np.ndarray):
    import shap

    est = model.model.named_steps["model"]
    try:
        return shap.Explainer(est, background)
    except Exception:
        fn = est.predict_proba if hasattr(est, "predict_proba") else est.predict
        return shap.Explainer(fn, background)


def _call(explainer, X):
    try:
        return explainer(X, check_additivity=False)
    except TypeError:
        return explainer(X)


def _shap_values(model, X: pd.DataFrame, background_rows: int = 100) -> np.ndarray:
    Xt = _transformed(model, X)
    rng = np.random.RandomState(0)
    bg = Xt[rng.choice(len(Xt), min(background_rows, len(Xt)), replace=False)]
    explainer = _shap_explainer(model, bg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = _call(explainer, Xt[: min(len(Xt), 500)])
    vals = np.asarray(sv.values)
    if vals.ndim == 3:  # (rows, features, classes)
        vals = np.abs(vals).mean(axis=2)
    return vals


def _shap_global(model, X: pd.DataFrame, top_n: int) -> pd.DataFrame:
    vals = np.abs(_shap_values(model, X)).mean(axis=0)
    grouped = _group_to_columns(model, vals).sort_values(ascending=False)
    df = pd.DataFrame({"feature": grouped.index, "importance": grouped.values})
    df.attrs["method"] = "shap"
    return df.head(top_n).reset_index(drop=True)


def explain_row(model, row: dict[str, Any] | pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Contribution of each input column to one prediction (SHAP)."""
    if not _has_shap():
        raise ImportError("explain_prediction needs SHAP: pip install shap")
    import shap

    X_row = model._align(row).iloc[:1]
    bg_X = model._holdout[0] if getattr(model, "_holdout", None) is not None else X_row
    bg = _transformed(model, bg_X.iloc[:100])
    explainer = _shap_explainer(model, bg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = _call(explainer, _transformed(model, X_row))
    vals = np.asarray(sv.values)[0]
    if vals.ndim == 2:  # (features, classes): explain the predicted class
        est = model.model.named_steps["model"]
        cls = int(np.asarray(est.predict(_transformed(model, X_row)))[0]) if model._label_encoder is not None else 0
        vals = vals[:, cls if cls < vals.shape[1] else -1]
    grouped = _group_to_columns(model, vals)
    order = grouped.abs().sort_values(ascending=False).index
    df = pd.DataFrame({
        "feature": order,
        "value": [X_row.iloc[0].get(c, None) for c in order],
        "contribution": grouped[order].values,
    })
    _ = shap  # keep import for clarity
    return df.head(top_n).reset_index(drop=True)
