"""
Machine Learning - Automated ML model training and evaluation.

Provides automated model selection, preprocessing, and evaluation for regression
and classification tasks.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, get_scorer, make_scorer, mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# Regression models
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
    VotingClassifier, VotingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Optional imports
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


from .base import FORMAT_KEY, TYPE_KEY, GuruModel, hybridmethod

TaskType = Literal["regression", "classification", "auto"]

# Friendly metric names -> scikit-learn scorer names. "{avg}" is replaced by
# "" for binary targets and "_weighted" for multi-class targets.
METRIC_ALIASES: dict[str, str] = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1{avg}",
    "recall": "recall{avg}",
    "sensitivity": "recall{avg}",
    "precision": "precision{avg}",
    "roc_auc": "roc_auc{ovr}",
    "auc": "roc_auc{ovr}",
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mape": "neg_mean_absolute_percentage_error",
    "median_ae": "neg_median_absolute_error",
}

# A text column whose values average more than this many characters, and
# that has many distinct values, is treated as free text (TF-IDF) instead
# of a category (one-hot).
_FREE_TEXT_MIN_CHARS = 25

# Model selection on larger tables: every candidate is screened on a small
# sample, and only the best few are cross-validated on (up to) this many rows.
_SCREEN_ROWS = 2_000
_SELECT_ROWS = 20_000
_FINALISTS = 4
# Training time of these grows too fast with the number of rows to be useful on
# larger tables, where hist_gradient_boosting is both faster and as accurate.
_MAX_ROWS = {"svm": 4_000, "mlp": 4_000, "knn": 10_000, "gradient_boosting": 10_000}
_SMALL_DATA_ROWS = 10_000
# One-hot encode at most this many values per column; the rest become "other".
_MAX_CATEGORIES = 50


class DataLeakageWarning(UserWarning):
    """A feature gives away the target, so the scores can't be trusted."""


def _resolve_scoring(metric: Any, task_type: str, n_classes: int = 2):
    """Turn a metric name or function into something cross_val_score accepts."""
    if metric is None:
        return "r2" if task_type == "regression" else "accuracy"
    if callable(metric) and not isinstance(metric, str):
        # A plain function f(y_true, y_pred) -> score (higher is better)
        if hasattr(metric, "_score_func") or hasattr(metric, "_sign"):
            return metric  # already a scorer
        return make_scorer(metric)
    name = str(metric).lower()
    if name in METRIC_ALIASES:
        multiclass = n_classes > 2
        name = METRIC_ALIASES[name].format(
            avg="_weighted" if multiclass else "",
            ovr="_ovr_weighted" if multiclass else "",
        )
    get_scorer(name)  # raises a clear error for unknown names
    return name


def _scorer_value(scoring, estimator, X, y) -> float:
    return float(get_scorer(scoring)(estimator, X, y) if isinstance(scoring, str)
                 else scoring(estimator, X, y))


def _make_one_hot_encoder() -> OneHotEncoder:
    """Dense OneHotEncoder that works on every scikit-learn version.

    ``sparse`` was renamed to ``sparse_output`` in scikit-learn 1.2 and the
    old name was removed in 1.4.
    """
    try:
        return OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                             max_categories=_MAX_CATEGORIES)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _few_whole_numbers(y: pd.Series) -> bool:
    """True when whole-number targets look like class codes, not amounts.

    Counts such as age, rooms or rings have dozens of distinct values and are
    regression targets however many rows there are.
    """
    n_unique = y.nunique()
    return n_unique <= 10 or (n_unique <= 20 and n_unique / len(y) < 0.05)


def _is_categorical_like(series: pd.Series) -> bool:
    """True for text, categorical and boolean columns.

    pandas 3 stores text as the ``str`` dtype instead of ``object``, so a
    plain ``dtype == object`` check is not enough.
    """
    dtype = series.dtype
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(dtype)
    )


class _TextColumn(BaseEstimator, TransformerMixin):
    """Pick one free-text column as a list of strings (for TF-IDF)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        col = pd.DataFrame(X).iloc[:, 0]
        return col.astype(object).where(col.notna(), "").astype(str).tolist()


class _ObjectCaster(BaseEstimator, TransformerMixin):
    """Cast columns to ``object`` with ``np.nan`` for missing values."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).astype(object)
        return frame.where(pd.notna(frame), np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


@dataclass
class ModelMetrics:
    """Metrics from model evaluation."""
    # Regression metrics
    train_r2: float | None = None
    test_r2: float | None = None
    train_mse: float | None = None
    test_mse: float | None = None
    train_mae: float | None = None
    test_mae: float | None = None
    
    # Classification metrics
    train_accuracy: float | None = None
    test_accuracy: float | None = None
    train_f1: float | None = None
    test_f1: float | None = None
    classification_report: str | None = None
    # Metric you asked for with ``metric=`` (e.g. {"test_recall": 0.91})
    extra: dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        out = {k: v for k, v in self.__dict__.items() if v is not None and k != "extra"}
        out.update(self.extra)
        return out


@dataclass
class ModelResult:
    """Result from model training."""
    pipeline: Pipeline
    metrics: ModelMetrics
    model_name: str
    feature_names: list[str]
    target_name: str
    task_type: str


class MLModelAnalysis(GuruModel):
    """
    Automated Machine Learning model analysis and training.
    
    Supports both regression and classification tasks with automatic
    model selection, preprocessing, and evaluation.
    
    Args:
        task_type: Type of task ('regression', 'classification', or 'auto')
        auto_feature_engineering: Whether to automatically engineer date features
        metric: What "best model" means. A name such as ``"accuracy"``,
            ``"f1"``, ``"recall"``, ``"roc_auc"``, ``"r2"``, ``"mae"``,
            ``"rmse"``, ``"mape"``, any scikit-learn scorer name, or a
            function ``f(y_true, y_pred)`` where higher is better.
            Use ``"recall"`` or ``"f1"`` for rare events such as fraud or
            disease, where accuracy is misleading.
        class_weight: ``"balanced"`` to give rare classes more weight in
            every model that supports it, or a dict ``{label: weight}``.
        models: Which models to try. ``None`` tries all built-in ones; a list
            of names limits the search; a dict ``{name: estimator}`` or a
            single scikit-learn compatible estimator (XGBoost, CatBoost,
            your own ...) adds or replaces models.
        preprocessor: Your own scikit-learn transformer to use instead of the
            automatic one (imputation, scaling, one-hot, TF-IDF).
        text_columns: Columns to treat as free text (TF-IDF). ``None``
            detects long text automatically; ``[]`` turns it off.
        cv: Cross-validation folds used to compare models.
        time_budget: Stop comparing models after about this many seconds and
            use the best one so far (a model that is already training is
            allowed to finish). ``None`` means no limit.
        auto_clean: Drop ID-like and empty columns and read numbers stored as
            text (``"1,200"``) as numbers. What was done is in ``cleaning_``.
        check_leakage: Warn (``DataLeakageWarning``) when a single column
            predicts the target almost perfectly.
        refit: After measuring the model on held-out rows, train it once more
            on all rows, so that the model you use has seen all your data.
            ``evaluate()`` keeps reporting the held-out result.
        blend: Also try the average of the three best models, and use it when
            it scores higher (skipped with ``class_weight`` or ``models``).
        random_state: Seed for splits and models.
        verbose: Print progress and metrics.

    Example:
        >>> analyzer = MLModelAnalysis(task_type="auto")
        >>> result = analyzer.train_and_evaluate(
        ...     csv_file="data.csv",
        ...     target_column="price",
        ...     save_path="model.joblib"
        ... )
        >>> prediction = analyzer.predict({"feature1": 25, "feature2": "category_a"})
    """

    gurulearn_type = "tabular"

    def __init__(
        self, 
        task_type: TaskType = "auto",
        auto_feature_engineering: bool = True,
        metric: str | Any | None = None,
        class_weight: str | dict | None = None,
        models: Any = None,
        preprocessor: Any = None,
        text_columns: list[str] | None = None,
        cv: int = 5,
        random_state: int = 42,
        verbose: bool = True,
        time_budget: float | None = 60,
        auto_clean: bool = True,
        check_leakage: bool = True,
        blend: bool = True,
        refit: bool = True,
    ):
        if task_type not in ("auto", "regression", "classification"):
            raise ValueError("task_type must be 'auto', 'regression' or 'classification'")
        self.task_type = task_type
        self.auto_feature_engineering = auto_feature_engineering
        self.metric = metric
        self.class_weight = class_weight
        self.custom_preprocessor = preprocessor
        self.text_columns = text_columns
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.time_budget = time_budget
        self.auto_clean = auto_clean
        self.check_leakage = check_leakage
        self.blend = blend
        self.refit = refit
        self._measured_model: Pipeline | None = None  # fitted without the held-out rows
        self.cleaning_: list[str] = []
        self.leaky_columns_: list[str] = []
        self.screening_scores: dict[str, float] = {}
        self._numeric_text_columns: list[str] = []
        self._own_models = models is not None
        self.result: ModelResult | None = None
        self.model_scores: dict[str, float] = {}
        self._text_columns: list[str] = []
        self._schema: list[dict[str, Any]] = []
        self._holdout: tuple[pd.DataFrame, np.ndarray] | None = None
        self.model: Pipeline | None = None
        self.preprocessor: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.target_name: str = ""
        self._label_encoder: LabelEncoder | None = None
        self._feature_columns: list[str] = []
        self._date_columns: list[str] = []
        self._initialize_models()
        self._apply_model_choice(models)

    # ------------------------------------------------------------------
    # Model registry
    # ------------------------------------------------------------------
    def _log(self, *args: Any) -> None:
        if self.verbose:
            print(*args)

    def _apply_model_choice(self, models: Any) -> None:
        """Restrict or extend the candidate models (see ``models`` argument)."""
        if models is None:
            return
        if isinstance(models, str):
            models = [models]
        if isinstance(models, (list, tuple, set)) and all(isinstance(m, str) for m in models):
            unknown = [m for m in models
                       if m not in self.regression_models and m not in self.classification_models]
            if unknown:
                raise ValueError(
                    f"Unknown model(s) {unknown}. Built-in: "
                    f"{sorted(set(self.regression_models) | set(self.classification_models))}"
                )
            self.regression_models = {k: v for k, v in self.regression_models.items() if k in models}
            self.classification_models = {
                k: v for k, v in self.classification_models.items() if k in models
            }
            return
        if hasattr(models, "fit") and not isinstance(models, dict):
            models = {type(models).__name__.lower(): models}
        if isinstance(models, (list, tuple)):
            models = {type(m).__name__.lower(): m for m in models}
        if not isinstance(models, dict):
            raise TypeError("models must be None, a list of names, an estimator or a dict")
        self.regression_models, self.classification_models = {}, {}
        for name, est in models.items():
            self.add_model(name, est)

    def add_model(self, name: str, estimator: Any, task: str | None = None) -> "MLModelAnalysis":
        """Add any scikit-learn compatible estimator to the candidates.

        Args:
            name: Name used in comparisons and reports.
            estimator: An unfitted estimator (needs ``fit`` and ``predict``).
            task: ``"regression"``, ``"classification"`` or None to infer
                it from the estimator.
        """
        if not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
            raise TypeError(f"{name!r} is not an estimator (needs fit and predict)")
        if task is None:
            est_type = getattr(estimator, "_estimator_type", None)
            try:  # scikit-learn >= 1.6
                from sklearn.utils import get_tags

                est_type = get_tags(estimator).estimator_type or est_type
            except Exception:
                pass
            task = {"regressor": "regression", "classifier": "classification"}.get(est_type)
        if task in (None, "regression"):
            self.regression_models[name] = estimator
        if task in (None, "classification"):
            self.classification_models[name] = estimator
        return self

    @property
    def available_models(self) -> dict[str, list[str]]:
        return {"regression": list(self.regression_models),
                "classification": list(self.classification_models)}

    def _prepare_estimator(self, estimator: Any, task_type: str) -> Any:
        est = clone(estimator)
        if task_type == "classification" and self.class_weight is not None:
            params = est.get_params()
            if "class_weight" in params:
                cw = self.class_weight
                if isinstance(cw, dict) and self._label_encoder is not None:
                    classes = [str(c) for c in self._label_encoder.classes_]
                    cw = {classes.index(str(k)): v for k, v in cw.items() if str(k) in classes}
                est.set_params(class_weight=cw)
        if "random_state" in est.get_params() and est.get_params()["random_state"] is None:
            try:
                est.set_params(random_state=self.random_state)
            except ValueError:
                pass
        return est

    def _sample_weight(self, y: np.ndarray, estimator: Any) -> np.ndarray | None:
        """Balanced sample weights for models without a class_weight option."""
        if self.class_weight is None or "class_weight" in estimator.get_params():
            return None
        try:
            import inspect

            if "sample_weight" not in inspect.signature(estimator.fit).parameters:
                return None
        except (TypeError, ValueError):
            return None
        from sklearn.utils.class_weight import compute_sample_weight

        cw = self.class_weight
        if isinstance(cw, dict) and self._label_encoder is not None:
            classes = [str(c) for c in self._label_encoder.classes_]
            cw = {classes.index(str(k)): v for k, v in cw.items() if str(k) in classes}
        return compute_sample_weight(cw, y)

    def _initialize_models(self) -> None:
        """Initialize available models for both tasks."""
        # Fast, strong models come first so that a time budget still tries them.
        self.regression_models = {
            "linear_regression": LinearRegression(),
            "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=42),
            "decision_tree": DecisionTreeRegressor(random_state=42),
            "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "extra_trees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
            "svm": SVR(),
            "knn": KNeighborsRegressor(),
            "ada_boost": AdaBoostRegressor(random_state=42),
            "mlp": MLPRegressor(max_iter=500, random_state=42),
        }
        
        self.classification_models = {
            "logistic_regression": LogisticRegression(max_iter=500, random_state=42),
            "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=42),
            "decision_tree": DecisionTreeClassifier(random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "extra_trees": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
            "svm": SVC(probability=True, random_state=42),
            "knn": KNeighborsClassifier(),
            "ada_boost": AdaBoostClassifier(random_state=42),
            "mlp": MLPClassifier(max_iter=500, random_state=42),
        }
        
        # Add XGBoost if available
        if HAS_XGBOOST:
            self.regression_models["xgboost"] = XGBRegressor(random_state=42, n_jobs=-1)
            self.classification_models["xgboost"] = XGBClassifier(random_state=42, n_jobs=-1)
        
        # Add LightGBM if available
        if HAS_LIGHTGBM:
            self.regression_models["lightgbm"] = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
            self.classification_models["lightgbm"] = LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)

    def _detect_task_type(self, y: pd.Series) -> str:
        """Auto-detect whether task is regression or classification."""
        y = y.dropna()
        if len(y) == 0:
            raise ValueError("Target column contains no values.")

        if _is_categorical_like(y) or not pd.api.types.is_numeric_dtype(y.dtype):
            return "classification"

        # Floats with real fractional parts are continuous targets.
        if pd.api.types.is_float_dtype(y.dtype) and not np.all(np.mod(y.to_numpy(), 1) == 0):
            return "regression"

        return "classification" if _few_whole_numbers(y) else "regression"

    @staticmethod
    def _to_datetime(series: pd.Series) -> pd.Series:
        """Parse a column as dates without noisy format-inference warnings."""
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            return series
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(series, errors="coerce")

    def _find_date_columns(self, df: pd.DataFrame, target_column: str | None) -> list[str]:
        """Find columns that hold dates.

        Only datetime and text columns are considered. Numeric columns are
        never treated as dates: ``pd.to_datetime`` happily turns any number
        into a timestamp, which used to wipe out every numeric feature.
        """
        date_cols = []
        for col in df.columns:
            if col == target_column:
                continue
            series = df[col]
            if pd.api.types.is_datetime64_any_dtype(series.dtype):
                date_cols.append(col)
                continue
            if pd.api.types.is_bool_dtype(series.dtype) or not (
                pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
            ):
                continue
            non_null = series.dropna()
            if non_null.empty:
                continue
            # Plain numbers stored as text are not dates either.
            if pd.to_numeric(non_null, errors="coerce").notna().mean() > 0.5:
                continue
            try:
                parsed = self._to_datetime(non_null)
            except (TypeError, ValueError, OverflowError):
                continue
            if parsed.notna().mean() > 0.5:  # At least 50% valid dates
                date_cols.append(col)
        return date_cols

    def _engineer_date_features(
        self,
        df: pd.DataFrame,
        target_column: str | None,
        date_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Extract features from date columns.

        Args:
            df: Input frame.
            target_column: Column to leave untouched.
            date_cols: Columns to expand. Detected automatically when None.
        """
        df = df.copy()
        if date_cols is None:
            date_cols = self._find_date_columns(df, target_column)
        date_cols = [c for c in date_cols if c in df.columns]

        for col in date_cols:
            dt_col = self._to_datetime(df[col])
            df[f"{col}_year"] = dt_col.dt.year
            df[f"{col}_month"] = dt_col.dt.month
            df[f"{col}_day"] = dt_col.dt.day
            df[f"{col}_dayofweek"] = dt_col.dt.day_of_week
            df[f"{col}_quarter"] = dt_col.dt.quarter
        
        df = df.drop(columns=date_cols)
        return df

    def _find_text_columns(self, X: pd.DataFrame) -> list[str]:
        """Columns holding free text (notes, reviews, descriptions)."""
        if self.text_columns is not None:
            missing = [c for c in self.text_columns if c not in X.columns]
            if missing:
                raise ValueError(f"text_columns not found in data: {missing}")
            return list(self.text_columns)
        found = []
        for col in X.columns:
            series = X[col]
            if pd.api.types.is_bool_dtype(series.dtype) or isinstance(series.dtype, pd.CategoricalDtype):
                continue
            if not (pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)):
                continue
            values = series.dropna().astype(str)
            if values.empty:
                continue
            many_distinct = values.nunique() > max(20, 0.3 * len(values))
            long = values.str.len().mean() >= _FREE_TEXT_MIN_CHARS
            wordy = values.str.count(r"\s+").mean() >= 2
            if many_distinct and long and wordy:
                found.append(col)
        return found

    def _create_preprocessor(self, X: pd.DataFrame) -> Any:
        """Create preprocessing pipeline for features."""
        if self.custom_preprocessor is not None:
            return clone(self.custom_preprocessor)
        text_features = [c for c in self._text_columns if c in X.columns]
        categorical_features = [
            c for c in X.columns if _is_categorical_like(X[c]) and c not in text_features
        ]
        numeric_features = [
            c for c in X.columns
            if c not in categorical_features and pd.api.types.is_numeric_dtype(X[c].dtype)
        ]
        if not numeric_features and not categorical_features and not text_features:
            raise ValueError("No usable feature columns found (need numeric or text columns).")

        transformers = []
        if numeric_features:
            transformers.append(("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_features))
        if categorical_features:
            transformers.append(("cat", Pipeline([
                # Cast to plain objects so the imputer accepts pandas'
                # str / boolean / category dtypes on every version.
                ("to_object", _ObjectCaster()),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_one_hot_encoder()),
            ]), categorical_features))
        for col in text_features:
            transformers.append((f"text_{col}", Pipeline([
                ("select", _TextColumn()),
                ("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2),
                                          min_df=1, sublinear_tf=True)),
            ]), [col]))

        # Columns that are neither numeric nor text (e.g. leftover datetimes)
        # are dropped: passing them through breaks most estimators.
        # Dense output keeps every built-in model working (TF-IDF is sparse)
        return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)

    def _get_feature_names(self, preprocessor: Any, X: pd.DataFrame) -> list[str]:
        """Extract feature names after preprocessing."""
        feature_names: list[str] = []
        if not isinstance(preprocessor, ColumnTransformer):
            try:
                return [str(n) for n in preprocessor.get_feature_names_out()]
            except Exception:
                return [str(c) for c in X.columns]
        for name, transformer, features in preprocessor.transformers_:
            if name == "remainder" or transformer == "drop":
                continue
            features = list(features)
            last_step = transformer.steps[-1][1] if isinstance(transformer, Pipeline) else transformer
            if isinstance(last_step, TfidfVectorizer):
                feature_names.extend(f"{features[0]}:{w}" for w in last_step.get_feature_names_out())
                continue
            if isinstance(last_step, OneHotEncoder):
                try:
                    feature_names.extend(str(n) for n in last_step.get_feature_names_out(features))
                    continue
                except Exception:
                    pass
            feature_names.extend(str(f) for f in features)
        return feature_names

    def _clean_columns(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """Repairs that every real-world table needs (see ``auto_clean``)."""
        from .doctor import _clean_number_text, _placeholder_mask, is_id_name

        n = len(df)
        keep_text = set(self.text_columns or [])
        numbers, ids, empty = [], [], []
        for col in df.columns:
            if col == target_column or col in keep_text or col in self._date_columns:
                continue
            series = df[col]
            values = series.dropna()
            if values.empty:
                empty.append(col)
                continue
            is_text = _is_text_dtype(series)
            if is_text:
                values = values[~_placeholder_mask(values)]
                # Codes such as "00501" are labels, not amounts
                coded = values.astype(str).str.match(r"\s*0\d").any()
                if len(values) and not coded and _clean_number_text(values).notna().mean() >= 0.95:
                    numbers.append(col)
                    continue
            unique = values.nunique()
            if n >= 20 and unique >= 0.98 * n:
                if is_text:
                    text = values.astype(str)
                    sentence = (text.str.len().mean() >= _FREE_TEXT_MIN_CHARS
                                and text.str.count(r"\s+").mean() >= 2)
                    if not sentence:
                        ids.append(col)
                elif pd.api.types.is_integer_dtype(series.dtype) and unique == n and is_id_name(col):
                    ids.append(col)
        if len(ids) + len(empty) >= df.shape[1] - 1:  # never drop every feature
            ids = []
        self._numeric_text_columns = numbers
        self.cleaning_ = []
        for cols, what in ((numbers, "read text as numbers"), (ids, "ignored ID-like columns"),
                           (empty, "ignored empty columns")):
            if cols:
                self.cleaning_.append(f"{what}: {', '.join(map(str, cols))}")
                self._log(f"Cleaning - {self.cleaning_[-1]}")
        return self._convert_numbers(df.drop(columns=ids + empty))

    def _convert_numbers(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._numeric_text_columns:
            return df
        from .doctor import _clean_number_text

        df = df.copy()
        for col in self._numeric_text_columns:
            if col in df.columns:
                df[col] = _clean_number_text(df[col]).astype(float)
        return df

    def _warn_about_leaks(self, X: pd.DataFrame, y: np.ndarray, task_type: str) -> None:
        from .doctor import find_leaks

        self.leaky_columns_ = find_leaks(X, y, task_type, seed=self.random_state)
        if self.leaky_columns_:
            cols = self.leaky_columns_
            warnings.warn(
                f"{'Column' if len(cols) == 1 else 'Columns'} {', '.join(map(repr, cols))} "
                f"{'gives' if len(cols) == 1 else 'give'} away '{self.target_name}' almost perfectly, "
                "so the scores are probably too good to be true. Unless you will know the value "
                f"before the outcome happens, train again with drop_columns={cols}.",
                DataLeakageWarning, stacklevel=4)

    def _prepare_frame(self, csv_file: str | Path | pd.DataFrame, target_column: str):
        """Load data, engineer date features and split into X / y."""
        from .io import read

        df = read(csv_file)
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. Available: {list(df.columns)}"
            )

        # Rows without a target cannot be used for training.
        df = df[df[target_column].notna()].reset_index(drop=True)
        if len(df) < 2:
            raise ValueError("Need at least 2 rows with a non-empty target to train.")

        self._date_columns = (
            self._find_date_columns(df, target_column) if self.auto_feature_engineering else []
        )
        self._numeric_text_columns, self.cleaning_ = [], []
        if self.auto_clean:
            df = self._clean_columns(df, target_column)
        if self._date_columns:
            df = self._engineer_date_features(df, target_column, self._date_columns)

        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y

    @staticmethod
    def _make_cv(y: np.ndarray, task_type: str, cv: int, random_state: int = 42):
        """Build a CV splitter that is valid for the data (or None if impossible)."""
        if task_type == "classification":
            min_class = int(np.bincount(np.asarray(y)).min()) if len(y) else 0
            n_splits = min(cv, min_class)
            if n_splits < 2:
                return None
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        n_splits = min(cv, len(y))
        if n_splits < 2:
            return None
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def _evaluate_model(
        self, model, X: pd.DataFrame, y: np.ndarray, task_type: str, cv: int | None = None
    ) -> float:
        """Evaluate a model with cross-validation.

        The preprocessor is refit inside every fold, so no statistics from
        the validation fold leak into training.
        """
        n_classes = len(np.unique(y)) if task_type == "classification" else 0
        scoring = _resolve_scoring(self.metric, task_type, n_classes)
        splitter = self._make_cv(y, task_type, cv or self.cv, self.random_state)
        if splitter is None:
            return -np.inf
        model = self._prepare_estimator(model, task_type)
        pipeline = Pipeline([
            ("preprocessor", self._create_preprocessor(X)),
            ("model", model),
        ])
        fit_params = {}
        weights = self._sample_weight(y, model) if task_type == "classification" else None
        if weights is not None:
            fit_params["model__sample_weight"] = weights
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kwargs = {"error_score": "raise"}
                if fit_params:
                    try:  # scikit-learn >= 1.4
                        scores = cross_val_score(pipeline, X, y, cv=splitter, scoring=scoring,
                                                 params=fit_params, **kwargs)
                    except TypeError:
                        scores = cross_val_score(pipeline, X, y, cv=splitter, scoring=scoring,
                                                 fit_params=fit_params, **kwargs)
                else:
                    scores = cross_val_score(pipeline, X, y, cv=splitter, scoring=scoring, **kwargs)
            return float(np.nanmean(scores))
        except Exception:
            return -np.inf

    def _sample_rows(self, X: pd.DataFrame, y: np.ndarray, n: int, task_type: str):
        """A random (stratified when possible) subset of ``n`` rows."""
        if len(X) <= n:
            return X, y
        stratify = y if task_type == "classification" and np.bincount(y).min() >= 2 else None
        try:
            X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=stratify,
                                              random_state=self.random_state)
        except ValueError:  # more classes than rows in the sample
            X_s, _, y_s, _ = train_test_split(X, y, train_size=n, random_state=self.random_state)
        return X_s, y_s

    def _auto_select_model(self, X: pd.DataFrame, y: np.ndarray, task_type: str) -> str:
        """Pick the best model by cross-validation.

        Small tables: every candidate is cross-validated on all rows. Larger
        ones: candidates are screened on a sample first and only the best few
        go through the full comparison, so the time grows slowly with size.
        """
        models = self.regression_models if task_type == "regression" else self.classification_models
        if not models:
            raise ValueError(f"No {task_type} models to choose from. Add one with add_model().")
        start = time.monotonic()
        self.model_scores, self.screening_scores = {}, {}
        if not self._own_models:
            models.pop("blend", None)  # left over from an earlier fit
        names = list(models)
        if not self._own_models:
            names = [n for n in names if len(X) <= _MAX_ROWS.get(n, len(X))]

        metric_name = self.metric if isinstance(self.metric, str) else (
            "custom" if self.metric is not None else ("r2" if task_type == "regression" else "accuracy"))

        seconds: dict[str, float] = {}

        def compare(names: list[str], X, y, cv: int) -> dict[str, float]:
            scores: dict[str, float] = {}
            for name in names:
                if scores and self.time_budget is not None and time.monotonic() - start > self.time_budget:
                    self._log(f"  time budget of {self.time_budget:g}s reached, "
                              f"not tried: {', '.join(n for n in names if n not in scores)}")
                    break
                began = time.monotonic()
                scores[name] = self._evaluate_model(models[name], X, y, task_type, cv)
                seconds[name] = time.monotonic() - began
                self._log(f"  {name}: {scores[name]:.4f}")
            return scores

        if len(X) > 2 * _SCREEN_ROWS and len(names) > _FINALISTS:
            X_s, y_s = self._sample_rows(X, y, _SCREEN_ROWS, task_type)
            self._log(f"Screening {len(names)} models on {len(X_s):,} rows ({metric_name})...")
            self.screening_scores = compare(names, X_s, y_s, min(3, self.cv))
            names = sorted(self.screening_scores, key=self.screening_scores.get, reverse=True)[:_FINALISTS]

        X_c, y_c = self._sample_rows(X, y, _SELECT_ROWS, task_type)
        cv = self.cv if len(X_c) <= _SMALL_DATA_ROWS else min(3, self.cv)
        self._log(f"Evaluating models ({metric_name}, {cv}-fold CV on {len(X_c):,} rows)...")
        self.model_scores = compare(names, X_c, y_c, cv)
        best = max(self.model_scores, key=self.model_scores.get)

        # Averaging the best few models is often a little better than any of them
        top = [n for n in sorted(self.model_scores, key=self.model_scores.get, reverse=True)
               if np.isfinite(self.model_scores[n])][:3]
        cost = sum(seconds[n] for n in top)  # a blend trains its three members
        in_time = self.time_budget is None or time.monotonic() - start + cost <= self.time_budget
        if self.blend and not self._own_models and self.class_weight is None and len(top) == 3 and in_time:
            members = [(n, self._prepare_estimator(models[n], task_type)) for n in top]
            models["blend"] = (VotingRegressor(members) if task_type == "regression"
                               else VotingClassifier(members, voting="soft"))
            self.model_scores.update(compare(["blend"], X_c, y_c, cv))
            if self.model_scores["blend"] > self.model_scores[best]:
                best = "blend"
                self._log(f"  blend = average of {', '.join(top)}")
        self._log(f"\nBest model: {best} (score: {self.model_scores[best]:.4f})")
        return best

    def _compute_metrics(self, y_train, train_pred, y_test, test_pred, task_type: str) -> ModelMetrics:
        if task_type == "regression":
            return ModelMetrics(
                train_r2=r2_score(y_train, train_pred),
                test_r2=r2_score(y_test, test_pred) if len(y_test) > 1 else None,
                train_mse=mean_squared_error(y_train, train_pred),
                test_mse=mean_squared_error(y_test, test_pred),
                train_mae=mean_absolute_error(y_train, train_pred),
                test_mae=mean_absolute_error(y_test, test_pred),
            )
        return ModelMetrics(
            train_accuracy=accuracy_score(y_train, train_pred),
            test_accuracy=accuracy_score(y_test, test_pred),
            train_f1=f1_score(y_train, train_pred, average="weighted", zero_division=0),
            test_f1=f1_score(y_test, test_pred, average="weighted", zero_division=0),
            classification_report=classification_report(
                y_test,
                test_pred,
                labels=np.arange(len(self._label_encoder.classes_)),
                target_names=[str(c) for c in self._label_encoder.classes_],
                zero_division=0,
            ),
        )

    def train_and_evaluate(
        self,
        csv_file: str | Path | pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        random_state: int | None = None,
        save_path: str | Path | None = None,
        model_name: str | None = None,
        drop_columns: list[str] | None = None,
    ) -> ModelResult:
        """
        Train and evaluate a model on the provided data.
        
        Args:
            csv_file: Data: a DataFrame, or a path/URL to CSV, Excel, Parquet,
                JSON ... (anything ``gurulearn.read`` understands)
            target_column: Name of the target column
            test_size: Fraction of data for testing
            random_state: Random seed for reproducibility (defaults to the
                one given to the constructor)
            save_path: Path to save the trained model (optional)
            model_name: Specific model to use (auto-selects if None)
            drop_columns: Columns to ignore, such as ids or names
            
        Returns:
            ModelResult with the trained pipeline and metrics
        """
        if random_state is not None:
            self.random_state = random_state
        random_state = self.random_state
        X, y = self._prepare_frame(csv_file, target_column)
        if drop_columns:
            X = X.drop(columns=[c for c in drop_columns if c in X.columns])
        self.target_name = target_column
        self._feature_columns = list(X.columns)
        self._text_columns = self._find_text_columns(X) if self.custom_preprocessor is None else []
        if self._text_columns:
            self._log(f"Free-text columns (TF-IDF): {self._text_columns}")
        
        # Detect task type
        if self.task_type == "auto":
            detected_type = self._detect_task_type(y)
            other = "classification" if detected_type == "regression" else "regression"
            self._log(f"Auto-detected task type: {detected_type} (wrong? pass task_type='{other}')")
        else:
            detected_type = self.task_type
        
        # Encode target for classification
        if detected_type == "classification":
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y.astype(str) if _is_categorical_like(y) else y)
        else:
            self._label_encoder = None
            y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
        
        if self.check_leakage:
            self._warn_about_leaks(X, y, detected_type)

        # Split raw data first; all preprocessing is fit on the training part only
        stratify = None
        if detected_type == "classification":
            counts = np.bincount(y)
            n_test = int(np.ceil(test_size * len(y))) if isinstance(test_size, float) else int(test_size)
            if counts.min() >= 2 and n_test >= len(counts):
                stratify = y
        X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        
        # Select model
        models = self.regression_models if detected_type == "regression" else self.classification_models
        
        if model_name is None:
            if len(models) == 1:
                model_name = next(iter(models))
            else:
                model_name = self._auto_select_model(X_train_orig, y_train_orig, detected_type)
        
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
        
        selected_model = self._prepare_estimator(models[model_name], detected_type)
        self.preprocessor = self._create_preprocessor(X_train_orig)
        
        # Create full pipeline
        self.model = Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", selected_model)
        ])

        def fit_pipeline(X_fit, y_fit) -> None:
            weights = (self._sample_weight(y_fit, selected_model)
                       if detected_type == "classification" else None)
            params = {} if weights is None else {"model__sample_weight": weights}
            self.model.fit(X_fit, y_fit, **params)

        fit_pipeline(X_train_orig, y_train_orig)
        self.feature_names = self._get_feature_names(self.preprocessor, X_train_orig)
        self._holdout = (X_test_orig, y_test_orig)
        self._schema = self._build_schema(X)
        self.task_type_ = detected_type
        
        # Evaluate
        train_pred = self.model.predict(X_train_orig)
        test_pred = self.model.predict(X_test_orig)
        metrics = self._compute_metrics(y_train_orig, train_pred, y_test_orig, test_pred, detected_type)
        if self.metric is not None:
            try:
                n_classes = len(self._label_encoder.classes_) if self._label_encoder is not None else 0
                scoring = _resolve_scoring(self.metric, detected_type, n_classes)
                key = f"test_{self.metric if isinstance(self.metric, str) else 'custom'}"
                value = _scorer_value(scoring, self.model, X_test_orig, y_test_orig)
                if isinstance(scoring, str) and scoring.startswith("neg_"):
                    value = -value  # report errors as positive numbers
                if key not in metrics.to_dict():
                    metrics.extra[key] = value
            except Exception:
                pass
        
        # The score is known, so the model people use may now learn from every row
        self._measured_model = self.model
        if self.refit:
            self.model = clone(self.model)
            fit_pipeline(X, y)
            self.preprocessor = self.model.named_steps["preprocessor"]
            self.feature_names = self._get_feature_names(self.preprocessor, X)

        # Print metrics
        if self.verbose:
            print(f"\n{'=' * 40}")
            print("Model Evaluation Metrics")
            print("=" * 40)
            for name, value in metrics.to_dict().items():
                if isinstance(value, float):
                    print(f"{name}: {value:.4f}")
                elif isinstance(value, str):
                    print(f"\n{name}:\n{value}")
                elif isinstance(value, dict):
                    for k, v in value.items():
                        print(f"{k}: {v:.4f}")
        
        self.result = ModelResult(
            pipeline=self.model,
            metrics=metrics,
            model_name=model_name,
            feature_names=self.feature_names,
            target_name=self.target_name,
            task_type=detected_type
        )

        # Save model
        if save_path:
            self._save_model(save_path, detected_type)
        
        return self.result

    # ------------------------------------------------------------------
    # Unified API
    # ------------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, data: Any, target: str | None = None, **kwargs: Any) -> "MLModelAnalysis":
        """Train on ``data`` to predict the ``target`` column. Returns self.

        Same options as :meth:`train_and_evaluate` (``test_size``,
        ``model_name``, ``save_path``, ``drop_columns`` ...). The result is
        kept in ``self.result``.
        """
        target = target or kwargs.pop("target_column", None)
        if target is None:
            raise ValueError("fit() needs target='<column to predict>'")
        self.train_and_evaluate(data, target, **kwargs)
        return self

    def evaluate(self, data: Any = None, target: str | None = None) -> dict[str, Any]:
        """Score the model on new labelled data (or the held-out test split)."""
        if self.model is None:
            raise ValueError("No model trained or loaded.")
        task = self._task()
        if data is None:
            if self._holdout is None:
                raise ValueError("Pass data= with the target column to evaluate.")
            X, y = self._holdout
            pred = (self._measured_model or self.model).predict(X)
        else:
            from .io import read

            df = read(data)
            target = target or self.target_name
            if target not in df.columns:
                raise ValueError(f"Target column '{target}' not found in data")
            df = df[df[target].notna()]
            y_raw = df[target]
            pred = self.predict(df.drop(columns=[target]))
            if self._label_encoder is not None:
                # Compare labels as text so 1 / "1" / 1.0 all match
                index = {str(c): i for i, c in enumerate(self._label_encoder.classes_)}
                y = np.array([index.get(str(v), -1) for v in y_raw])
                pred = np.array([index.get(str(v), -1) for v in pred])
            else:
                y = pd.to_numeric(y_raw).to_numpy(dtype=float)
        if task == "regression":
            out = {
                "r2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
                "mae": float(mean_absolute_error(y, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            }
        else:
            out = {
                "accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(_balanced_accuracy(y, pred)),
                "f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
                "precision": float(_precision(y, pred)),
                "recall": float(_recall(y, pred)),
            }
        out["n_samples"] = int(len(y))
        return out

    def predict_proba(self, input_data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
        """Class probabilities, one column per class (classification only)."""
        if self.model is None:
            raise ValueError("No model loaded.")
        if self._label_encoder is None:
            raise ValueError("predict_proba is only available for classification models.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The selected model does not provide probabilities.")
        df = self._align(input_data)
        proba = self.model.predict_proba(df)
        return pd.DataFrame(proba, columns=[str(c) for c in self._label_encoder.classes_])

    def _task(self) -> str:
        return getattr(self, "task_type_", None) or (
            "classification" if self._label_encoder is not None else "regression")

    def _build_schema(self, X: pd.DataFrame) -> list[dict[str, Any]]:
        schema = []
        for col in X.columns:
            s = X[col]
            entry: dict[str, Any] = {"name": str(col)}
            if col in self._text_columns:
                entry["type"] = "text"
            elif col in self._date_columns:
                entry["type"] = "date"
            elif pd.api.types.is_bool_dtype(s.dtype):
                entry["type"] = "bool"
            elif _is_categorical_like(s):
                entry["type"] = "category"
                entry["choices"] = [str(v) for v in s.dropna().astype(str).value_counts().index[:200]]
            elif pd.api.types.is_numeric_dtype(s.dtype):
                entry["type"] = "number"
                if s.notna().any():
                    entry["min"], entry["max"] = float(s.min()), float(s.max())
                    entry["default"] = float(s.median())
            else:
                entry["type"] = "text"
            schema.append(entry)
        return schema

    def input_schema(self) -> list[dict[str, Any]]:
        if self._schema:
            return self._schema
        return [{"name": c, "type": "number"} for c in self._feature_columns]

    def summary(self) -> dict[str, Any]:
        return {
            "type": self.gurulearn_type,
            "task": self._task() if self.model is not None else self.task_type,
            "target": self.target_name,
            "model": self.result.model_name if self.result else (
                type(self.model.named_steps["model"]).__name__ if self.model is not None else None),
            "metric": self.metric if isinstance(self.metric, str) else None,
            "features": list(self._feature_columns),
            "classes": [str(c) for c in self._label_encoder.classes_] if self._label_encoder is not None else None,
            "model_scores": dict(self.model_scores),
            "metrics": self.result.metrics.to_dict() if self.result else {},
            "possible_leaks": list(self.leaky_columns_),
        }

    def explain(self, data: Any = None, target: str | None = None, method: str = "auto",
                top_n: int = 20, n_repeats: int = 5) -> pd.DataFrame:
        """Which input columns drive the predictions?

        Uses SHAP when installed (``method="shap"`` or ``"auto"``) and
        otherwise permutation importance on the held-out data (or on
        ``data`` when given). Returns a DataFrame sorted by importance,
        measured on the original columns (not one-hot pieces).
        """
        from .explain import explain_tabular

        return explain_tabular(self, data=data, target=target, method=method,
                               top_n=top_n, n_repeats=n_repeats)

    def explain_prediction(self, row: dict[str, Any] | pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """Why did the model make this prediction? (one row; needs ``shap``)."""
        from .explain import explain_row

        return explain_row(self, row, top_n=top_n)

    def save(self, path: str | Path) -> Path:
        """Save the trained model (``.joblib``)."""
        if self.model is None:
            raise ValueError("Nothing to save: train or load a model first.")
        path = Path(path)
        self._save_model(path, self._task())
        return path

    @hybridmethod
    def load(cls, path: str | Path) -> "MLModelAnalysis":  # type: ignore[misc]
        """``MLModelAnalysis.load(path)`` returns a new model loaded from ``path``."""
        obj = cls(verbose=False)
        obj.load_model(path)
        return obj

    @load.instancemethod
    def load(self, path: str | Path) -> "MLModelAnalysis":  # noqa: F811
        return self.load_model(path)

    def _save_model(self, path: str | Path, task_type: str) -> None:
        """Save the trained model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            TYPE_KEY: self.gurulearn_type,
            FORMAT_KEY: 2,
            "pipeline": self.model,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "task_type": task_type,
            "label_encoder": self._label_encoder,
            "feature_columns": self._feature_columns,
            "date_columns": self._date_columns,
            "numeric_text_columns": self._numeric_text_columns,
            "leaky_columns": self.leaky_columns_,
            "text_columns": self._text_columns,
            "schema": self._schema,
            "model_scores": self.model_scores,
            "metric": self.metric if isinstance(self.metric, str) else None,
            "model_name": self.result.model_name if self.result else None,
            "metrics": self.result.metrics.to_dict() if self.result else {},
        }
        
        joblib.dump(data, path)
        self._log(f"\nModel saved to {path}")

    def load_model(self, path: str | Path) -> "MLModelAnalysis":
        """
        Load a trained model.
        
        Args:
            path: Path to the saved model
            
        Returns:
            Self for method chaining
        """
        data = joblib.load(path)
        self.model = data["pipeline"]
        self.feature_names = data["feature_names"]
        self.target_name = data["target_name"]
        self.task_type = data["task_type"]
        self.task_type_ = data["task_type"]
        self._label_encoder = data.get("label_encoder")
        self._feature_columns = data.get("feature_columns", [])
        self._date_columns = data.get("date_columns", [])
        self._numeric_text_columns = data.get("numeric_text_columns", [])
        self.leaky_columns_ = data.get("leaky_columns", [])
        self._text_columns = data.get("text_columns", [])
        self._schema = data.get("schema", [])
        self.model_scores = data.get("model_scores", {})
        if data.get("metric"):
            self.metric = data["metric"]
        self.preprocessor = self.model.named_steps["preprocessor"]
        if data.get("model_name"):
            self.result = ModelResult(
                pipeline=self.model,
                metrics=ModelMetrics(**{k: v for k, v in data.get("metrics", {}).items()
                                        if k in ModelMetrics.__dataclass_fields__}),
                model_name=data["model_name"],
                feature_names=self.feature_names,
                target_name=self.target_name,
                task_type=self.task_type,
            )
        
        self._log(f"Model loaded from {path}")
        return self

    def _align(self, input_data: dict[str, Any] | pd.DataFrame | list) -> pd.DataFrame:
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        elif isinstance(input_data, list):
            df = pd.DataFrame(input_data)
        else:
            df = input_data.copy()

        df = self._convert_numbers(df)

        # Apply the same date feature engineering that was used in training
        if self._date_columns:
            df = self._engineer_date_features(df, None, self._date_columns)

        # Align columns with training; missing ones are imputed by the pipeline
        if self._feature_columns:
            for col in self._feature_columns:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[self._feature_columns]
        return df

    def predict(self, input_data: dict[str, Any] | pd.DataFrame | list) -> np.ndarray:
        """
        Make predictions with the trained model.
        
        Args:
            input_data: A dict (one row), a list of dicts, or a DataFrame
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("No model loaded. Call fit() / train_and_evaluate() or load() first.")
        
        df = self._align(input_data)
        predictions = self.model.predict(df)
        
        # Decode labels for classification
        if self._label_encoder is not None:
            predictions = self._label_encoder.inverse_transform(np.asarray(predictions).astype(int))
        
        return predictions

    def feature_importance(self, top_n: int | None = None) -> pd.DataFrame:
        """Model-based importance per (preprocessed) feature, if the model has it."""
        if self.model is None:
            raise ValueError("No model loaded.")
        model = self.model.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.abs(np.asarray(model.coef_, dtype=float))
            importances = coef.mean(axis=0) if coef.ndim > 1 else coef
        else:
            return pd.DataFrame(columns=["feature", "importance"])
        names = list(self.feature_names)
        if len(names) != len(importances):
            names = [f"feature_{i}" for i in range(len(importances))]
        df = pd.DataFrame({"feature": names, "importance": importances})
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        return df.head(top_n) if top_n else df

    def plot_feature_importance(self, top_n: int = 20, save_path: str | Path | None = "feature_importance.png",
                                show: bool = True) -> None:
        """
        Plot feature importance if available.
        
        Args:
            top_n: Number of top features to display
            save_path: Where to save the PNG (None to skip saving)
            show: Display the plot
        """
        imp = self.feature_importance(top_n)
        if imp.empty:
            print("Feature importance not available for this model type. Try explain().")
            return
        
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.barh(imp["feature"][::-1], imp["importance"][::-1])
        plt.xlabel("Importance")
        plt.title("Feature Importance")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close()

    def compare_models(
        self, 
        csv_file: str | Path | pd.DataFrame, 
        target_column: str, 
        cv: int | None = None
    ) -> pd.DataFrame:
        """
        Compare all available models using cross-validation.
        
        Args:
            csv_file: Data (DataFrame or any file ``gurulearn.read`` supports)
            target_column: Name of the target column
            cv: Number of cross-validation folds
            
        Returns:
            DataFrame with model comparison results
        """
        X, y = self._prepare_frame(csv_file, target_column)
        if self.custom_preprocessor is None:
            self._text_columns = self._find_text_columns(X)
        
        # Detect task type
        if self.task_type == "auto":
            detected_type = self._detect_task_type(y)
        else:
            detected_type = self.task_type
        
        if detected_type == "classification":
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y.astype(str) if _is_categorical_like(y) else y)
        else:
            y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
        
        models = self.regression_models if detected_type == "regression" else self.classification_models
        
        results = []
        for name, model in models.items():
            score = self._evaluate_model(model, X, y, detected_type, cv)
            if np.isfinite(score):
                results.append({"Model": name, "Score": score})
            else:
                results.append({"Model": name, "Score": np.nan, "Error": "evaluation failed"})
        
        comparison_df = pd.DataFrame(results).sort_values(
            "Score", ascending=False, na_position="last"
        )
        self.model_scores = {r["Model"]: r["Score"] for r in results}
        self._log("\nModel Comparison:")
        self._log(comparison_df.to_string(index=False))
        
        return comparison_df


def _is_text_dtype(series: pd.Series) -> bool:
    return _is_categorical_like(series) and not (
        isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series.dtype))


def _balanced_accuracy(y, pred) -> float:
    from sklearn.metrics import balanced_accuracy_score

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return balanced_accuracy_score(y, pred)


def _precision(y, pred) -> float:
    from sklearn.metrics import precision_score

    avg = "binary" if len(np.unique(np.concatenate([np.asarray(y), np.asarray(pred)]))) <= 2 else "weighted"
    return precision_score(y, pred, average=avg, zero_division=0)


def _recall(y, pred) -> float:
    from sklearn.metrics import recall_score

    avg = "binary" if len(np.unique(np.concatenate([np.asarray(y), np.asarray(pred)]))) <= 2 else "weighted"
    return recall_score(y, pred, average=avg, zero_division=0)
