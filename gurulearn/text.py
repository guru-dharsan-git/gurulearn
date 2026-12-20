"""
TextClassifier - classify short or long text into categories.

Sentiment, support-ticket routing, spam, clinical-note coding, survey
answers, legal clauses, news topics ... any "text -> label" problem.

The default engine is fast and dependency-free (TF-IDF + linear models,
picked by cross-validation). For better accuracy on small datasets or
non-English text, use sentence embeddings::

    TextClassifier(embeddings="sentence-transformers/all-MiniLM-L6-v2")

which needs ``pip install sentence-transformers``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from .base import FORMAT_KEY, TYPE_KEY, GuruModel, hybridmethod


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Turn text into sentence-transformer embeddings (scikit-learn step)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size

    def _model(self):
        if getattr(self, "_st", None) is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "Embeddings need: pip install sentence-transformers"
                ) from e
            self._st = SentenceTransformer(self.model_name)
        return self._st

    def fit(self, X, y=None):
        self._model()
        return self

    def transform(self, X):
        return np.asarray(self._model().encode(list(X), batch_size=self.batch_size,
                                               show_progress_bar=False))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_st", None)  # reloaded on demand
        return state


def _tfidf_features(language: str | None) -> FeatureUnion:
    stop = "english" if language in ("en", "english") else None
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000,
                                  sublinear_tf=True, stop_words=stop, strip_accents="unicode")),
        # Character n-grams handle typos, slang and languages without spaces
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1,
                                  max_features=50000, sublinear_tf=True)),
    ])


class TextClassifier(GuruModel):
    """Classify text into labels.

    Args:
        embeddings: ``None`` (default) for TF-IDF features, or the name of a
            sentence-transformers model for semantic embeddings.
        models: Classifiers to compare: names from ``"logistic_regression"``,
            ``"linear_svm"``, ``"naive_bayes"``, a scikit-learn estimator,
            or a dict of them. ``None`` tries all built-in ones.
        class_weight: ``"balanced"`` (default) so rare labels are not ignored.
        language: ``"english"`` removes English stop words; anything else
            keeps every word.
        metric: Selection metric (``"f1"`` by default, also ``"accuracy"``).
        verbose: Print progress.

    Example:
        >>> clf = TextClassifier().fit(df, text="review", target="sentiment")
        >>> clf.predict(["Loved it", "Never again"])
        array(['positive', 'negative'], dtype=object)
    """

    gurulearn_type = "text"

    BUILTIN = {
        "logistic_regression": lambda cw: LogisticRegression(max_iter=2000, C=4.0, class_weight=cw),
        "linear_svm": lambda cw: LinearSVC(C=0.5, class_weight=cw),
        "naive_bayes": lambda cw: ComplementNB(alpha=0.3),
    }

    def __init__(self, embeddings: str | None = None, models: Any = None,
                 class_weight: str | dict | None = "balanced", language: str | None = None,
                 metric: str = "f1", cv: int = 5, random_state: int = 42, verbose: bool = True):
        self.embeddings = embeddings
        self.models = models
        self.class_weight = class_weight
        self.language = language
        self.metric = metric
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.pipeline: Pipeline | None = None
        self.classes_: list[str] = []
        self.text_column: str = "text"
        self.target_name: str = "label"
        self.model_name: str | None = None
        self.model_scores: dict[str, float] = {}
        self.metrics: dict[str, Any] = {}
        self._holdout: tuple[list[str], np.ndarray] | None = None
        self._encoder = LabelEncoder()

    # ------------------------------------------------------------------
    def _log(self, *a: Any) -> None:
        if self.verbose:
            print(*a)

    @property
    def is_fitted(self) -> bool:
        return self.pipeline is not None

    def _candidates(self) -> dict[str, Any]:
        cw = self.class_weight
        models = self.models
        if models is None:
            names = list(self.BUILTIN)
            if self.embeddings:  # NB needs non-negative features
                names.remove("naive_bayes")
            return {n: self.BUILTIN[n](cw) for n in names}
        if isinstance(models, str):
            models = [models]
        if isinstance(models, dict):
            return dict(models)
        if hasattr(models, "fit"):
            return {type(models).__name__.lower(): models}
        out = {}
        for m in models:
            if isinstance(m, str):
                if m not in self.BUILTIN:
                    raise ValueError(f"Unknown model {m!r}. Built-in: {list(self.BUILTIN)}")
                out[m] = self.BUILTIN[m](cw)
            else:
                out[type(m).__name__.lower()] = m
        return out

    def _features(self):
        if self.embeddings:
            return SentenceEmbedder(self.embeddings)
        return _tfidf_features(self.language)

    @staticmethod
    def _clean(texts: Iterable[Any]) -> list[str]:
        return ["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t)
                for t in texts]

    def _split_input(self, data: Any, text: str | None, target: str | None,
                     labels: Any = None) -> tuple[list[str], Any]:
        if labels is not None:  # fit(texts, labels)
            return self._clean(data), list(labels)
        from .io import read

        df = read(data)
        target = target or self.target_name
        if target not in df.columns:
            raise ValueError(f"Label column '{target}' not found. Columns: {list(df.columns)}")
        if text is None:
            candidates = [c for c in df.columns if c != target and
                          (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))]
            if not candidates:
                raise ValueError("No text column found; pass text='<column>'")
            text = max(candidates, key=lambda c: df[c].astype(str).str.len().mean())
            self._log(f"Using text column: {text}")
        self.text_column, self.target_name = text, target
        df = df[df[target].notna()]
        return self._clean(df[text]), df[target].astype(str).tolist()

    def fit(self, data: Any, target: str | None = None, text: str | None = None,
            labels: Any = None, test_size: float = 0.2, model_name: str | None = None,
            save_path: str | Path | None = None) -> "TextClassifier":
        """Train the classifier.

        Use either ``fit(df_or_file, target="label", text="comment")`` or
        ``fit(list_of_texts, labels=list_of_labels)``.
        """
        if isinstance(target, (list, tuple, np.ndarray, pd.Series)) and labels is None:
            labels, target = target, None
        X, y_raw = self._split_input(data, text, target, labels)
        y_raw = [str(v) for v in y_raw]
        if len(set(y_raw)) < 2:
            raise ValueError("Need at least two different labels to train.")
        y = self._encoder.fit_transform(y_raw)
        self.classes_ = [str(c) for c in self._encoder.classes_]
        counts = np.bincount(y)
        stratify = y if counts.min() >= 2 and int(np.ceil(test_size * len(y))) >= len(counts) else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                                  random_state=self.random_state, stratify=stratify)

        candidates = self._candidates()
        scoring = {"f1": "f1_weighted", "accuracy": "accuracy",
                   "balanced_accuracy": "balanced_accuracy"}.get(self.metric, self.metric)
        if model_name is None and len(candidates) > 1:
            n_splits = min(self.cv, int(np.bincount(y_tr).min()))
            if n_splits >= 2:
                splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                           random_state=self.random_state)
                self._log(f"Comparing models ({self.metric}, {n_splits}-fold CV)...")
                feats = self._features()
                if self.embeddings:  # embed once, reuse for every model
                    feats.fit(X_tr)
                    X_feat = feats.transform(X_tr)
                for name, est in candidates.items():
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if self.embeddings:
                                scores = cross_val_score(clone(est), X_feat, y_tr, cv=splitter,
                                                         scoring=scoring)
                            else:
                                pipe = Pipeline([("features", clone(feats)), ("model", clone(est))])
                                scores = cross_val_score(pipe, X_tr, y_tr, cv=splitter, scoring=scoring)
                        self.model_scores[name] = float(np.mean(scores))
                    except Exception as e:  # pragma: no cover
                        self._log(f"  {name}: failed ({e})")
                        self.model_scores[name] = float("-inf")
                    self._log(f"  {name}: {self.model_scores[name]:.4f}")
                model_name = max(self.model_scores, key=self.model_scores.get)
        model_name = model_name or next(iter(candidates))
        if model_name not in candidates:
            raise ValueError(f"Unknown model {model_name!r}. Available: {list(candidates)}")
        self.model_name = model_name
        self._log(f"Selected model: {model_name}")

        self.pipeline = Pipeline([("features", self._features()),
                                  ("model", clone(candidates[model_name]))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline.fit(X_tr, y_tr)
        self._holdout = (X_te, y_te)
        self.metrics = self.evaluate()
        self._log(f"Test accuracy: {self.metrics['accuracy']:.4f}  F1: {self.metrics['f1']:.4f}")
        if save_path:
            self.save(save_path)
        return self

    def predict(self, texts: str | Iterable[str] | pd.DataFrame) -> np.ndarray:
        """Predict labels for one text or many."""
        if self.pipeline is None:
            raise ValueError("Train or load the model first.")
        single = isinstance(texts, str)
        if isinstance(texts, pd.DataFrame):
            texts = texts[self.text_column]
        elif isinstance(texts, dict):
            texts = [texts.get(self.text_column, next(iter(texts.values())))]
            single = True
        X = self._clean([texts] if single else texts)
        pred = self._encoder.inverse_transform(self.pipeline.predict(X))
        return pred.astype(object)

    def predict_proba(self, texts: str | Iterable[str]) -> pd.DataFrame:
        """Probability of each label (one row per text)."""
        if self.pipeline is None:
            raise ValueError("Train or load the model first.")
        X = self._clean([texts] if isinstance(texts, str) else texts)
        model = self.pipeline.named_steps["model"]
        feats = self.pipeline.named_steps["features"].transform(X)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(feats)
        else:  # LinearSVC: softmax of decision scores
            scores = np.atleast_2d(model.decision_function(feats))
            if scores.shape[0] == 1 and len(X) > 1 or scores.shape[1] == 1:
                scores = np.column_stack([-scores.ravel(), scores.ravel()])
            e = np.exp(scores - scores.max(axis=1, keepdims=True))
            proba = e / e.sum(axis=1, keepdims=True)
        return pd.DataFrame(proba, columns=self.classes_)

    def evaluate(self, data: Any = None, target: str | None = None, text: str | None = None,
                 labels: Any = None) -> dict[str, Any]:
        """Accuracy, weighted F1 and a per-label report."""
        if self.pipeline is None:
            raise ValueError("Train or load the model first.")
        if data is None:
            if self._holdout is None:
                raise ValueError("Pass data= to evaluate.")
            X, y = self._holdout
            y_true = self._encoder.inverse_transform(y)
        else:
            text = text or self.text_column
            X, y_true = self._split_input(data, text, target or self.target_name, labels)
        y_true = [str(v) for v in y_true]
        pred = list(self.predict(X)) if len(X) else []
        return {
            "accuracy": float(accuracy_score(y_true, pred)),
            "f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
            "n_samples": len(y_true),
            "report": classification_report(y_true, pred, zero_division=0),
        }

    def top_words(self, n: int = 15) -> pd.DataFrame:
        """The words and phrases that most push text towards each label."""
        if self.pipeline is None or self.embeddings:
            raise ValueError("top_words needs a trained TF-IDF model.")
        feats = self.pipeline.named_steps["features"]
        model = self.pipeline.named_steps["model"]
        words_vec = feats.transformer_list[0][1]
        names = np.asarray(words_vec.get_feature_names_out())
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
        elif hasattr(model, "feature_log_prob_"):
            coef = np.asarray(model.feature_log_prob_)
        else:
            raise ValueError("This model does not expose word weights.")
        coef = coef[:, : len(names)]
        if coef.shape[0] == 1:  # binary: one row for the positive class
            coef = np.vstack([-coef[0], coef[0]])
        rows = []
        for i, label in enumerate(self.classes_):
            for j in np.argsort(coef[i])[::-1][:n]:
                rows.append({"label": label, "word": names[j], "weight": float(coef[i, j])})
        return pd.DataFrame(rows)

    def explain(self, top_n: int = 15) -> pd.DataFrame:
        return self.top_words(top_n)

    # ------------------------------------------------------------------
    def input_schema(self) -> list[dict[str, Any]]:
        return [{"name": self.text_column, "type": "text"}]

    def summary(self) -> dict[str, Any]:
        return {"type": self.gurulearn_type, "model": self.model_name, "classes": self.classes_,
                "text_column": self.text_column, "target": self.target_name,
                "embeddings": self.embeddings, "model_scores": dict(self.model_scores),
                "metrics": {k: v for k, v in self.metrics.items() if k != "report"}}

    def save(self, path: str | Path) -> Path:
        if self.pipeline is None:
            raise ValueError("Nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({TYPE_KEY: self.gurulearn_type, FORMAT_KEY: 1, "pipeline": self.pipeline,
                     "encoder": self._encoder, "classes": self.classes_,
                     "text_column": self.text_column, "target": self.target_name,
                     "embeddings": self.embeddings, "model_name": self.model_name,
                     "model_scores": self.model_scores,
                     "metrics": self.metrics}, path)
        self._log(f"Model saved to {path}")
        return path

    @hybridmethod
    def load(cls, path: str | Path) -> "TextClassifier":  # type: ignore[misc]
        data = joblib.load(path)
        if data.get(TYPE_KEY) != "text":
            raise ValueError(f"{path} is not a TextClassifier file")
        obj = cls(embeddings=data.get("embeddings"), verbose=False)
        obj.pipeline = data["pipeline"]
        obj._encoder = data["encoder"]
        obj.classes_ = data["classes"]
        obj.text_column = data["text_column"]
        obj.target_name = data["target"]
        obj.model_name = data.get("model_name")
        obj.model_scores = data.get("model_scores", {})
        obj.metrics = data.get("metrics", {})
        return obj
