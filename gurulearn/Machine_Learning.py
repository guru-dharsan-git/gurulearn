"""
Machine Learning - Automated ML model training and evaluation.

Provides automated model selection, preprocessing, and evaluation for regression
and classification tasks.
"""

from __future__ import annotations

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
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# Regression models
from sklearn.ensemble import (
    AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor,
    AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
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


TaskType = Literal["regression", "classification", "auto"]


def _make_one_hot_encoder() -> OneHotEncoder:
    """Dense OneHotEncoder that works on every scikit-learn version.

    ``sparse`` was renamed to ``sparse_output`` in scikit-learn 1.2 and the
    old name was removed in 1.4.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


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
    
    def to_dict(self) -> dict[str, float | str | None]:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ModelResult:
    """Result from model training."""
    pipeline: Pipeline
    metrics: ModelMetrics
    model_name: str
    feature_names: list[str]
    target_name: str
    task_type: str


class MLModelAnalysis:
    """
    Automated Machine Learning model analysis and training.
    
    Supports both regression and classification tasks with automatic
    model selection, preprocessing, and evaluation.
    
    Args:
        task_type: Type of task ('regression', 'classification', or 'auto')
        auto_feature_engineering: Whether to automatically engineer date features
        
    Example:
        >>> analyzer = MLModelAnalysis(task_type="auto")
        >>> result = analyzer.train_and_evaluate(
        ...     csv_file="data.csv",
        ...     target_column="price",
        ...     save_path="model.joblib"
        ... )
        >>> prediction = analyzer.predict({"feature1": 25, "feature2": "category_a"})
    """

    def __init__(
        self, 
        task_type: TaskType = "auto",
        auto_feature_engineering: bool = True
    ):
        self.task_type = task_type
        self.auto_feature_engineering = auto_feature_engineering
        self.model: Pipeline | None = None
        self.preprocessor: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.target_name: str = ""
        self._label_encoder: LabelEncoder | None = None
        self._feature_columns: list[str] = []
        self._date_columns: list[str] = []
        self._initialize_models()

    def _initialize_models(self) -> None:
        """Initialize available models for both tasks."""
        self.regression_models = {
            "linear_regression": LinearRegression(),
            "decision_tree": DecisionTreeRegressor(random_state=42),
            "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
            "svm": SVR(),
            "knn": KNeighborsRegressor(),
            "ada_boost": AdaBoostRegressor(random_state=42),
            "mlp": MLPRegressor(max_iter=500, random_state=42),
        }
        
        self.classification_models = {
            "logistic_regression": LogisticRegression(max_iter=500, random_state=42),
            "decision_tree": DecisionTreeClassifier(random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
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

        n_unique = y.nunique()
        if n_unique <= 10 or n_unique / len(y) < 0.05:
            return "classification"

        return "regression"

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

    def _create_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """Create preprocessing pipeline for features."""
        categorical_features = [c for c in X.columns if _is_categorical_like(X[c])]
        numeric_features = [
            c for c in X.columns
            if c not in categorical_features and pd.api.types.is_numeric_dtype(X[c].dtype)
        ]
        if not numeric_features and not categorical_features:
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

        # Columns that are neither numeric nor text (e.g. leftover datetimes)
        # are dropped: passing them through breaks most estimators.
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _get_feature_names(self, preprocessor: ColumnTransformer, X: pd.DataFrame) -> list[str]:
        """Extract feature names after preprocessing."""
        feature_names: list[str] = []
        for name, transformer, features in preprocessor.transformers_:
            if name == "remainder" or transformer == "drop":
                continue
            features = list(features)
            last_step = transformer.steps[-1][1] if isinstance(transformer, Pipeline) else transformer
            if isinstance(last_step, OneHotEncoder):
                try:
                    feature_names.extend(str(n) for n in last_step.get_feature_names_out(features))
                    continue
                except Exception:
                    pass
            feature_names.extend(str(f) for f in features)
        return feature_names

    def _prepare_frame(self, csv_file: str | Path | pd.DataFrame, target_column: str):
        """Load data, engineer date features and split into X / y."""
        df = csv_file.copy() if isinstance(csv_file, pd.DataFrame) else pd.read_csv(csv_file)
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
        self, model, X: pd.DataFrame, y: np.ndarray, task_type: str, cv: int = 5
    ) -> float:
        """Evaluate a model with cross-validation.

        The preprocessor is refit inside every fold, so no statistics from
        the validation fold leak into training.
        """
        scoring = "r2" if task_type == "regression" else "accuracy"
        splitter = self._make_cv(y, task_type, cv)
        if splitter is None:
            return -np.inf
        pipeline = Pipeline([
            ("preprocessor", self._create_preprocessor(X)),
            ("model", model),
        ])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(pipeline, X, y, cv=splitter, scoring=scoring,
                                         error_score="raise")
            return float(np.nanmean(scores))
        except Exception:
            return -np.inf

    def _auto_select_model(self, X: pd.DataFrame, y: np.ndarray, task_type: str) -> str:
        """Automatically select the best model."""
        models = self.regression_models if task_type == "regression" else self.classification_models
        best_score = -np.inf
        best_model_name = list(models.keys())[0]
        
        print("Evaluating models...")
        for name, model in models.items():
            try:
                score = self._evaluate_model(clone(model), X, y, task_type)
                print(f"  {name}: {score:.4f}")
                if score > best_score:
                    best_score = score
                    best_model_name = name
            except Exception as e:
                print(f"  {name}: Error - {e}")
        
        print(f"\nBest model: {best_model_name} (score: {best_score:.4f})")
        return best_model_name

    def train_and_evaluate(
        self,
        csv_file: str | Path | pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        save_path: str | Path | None = None,
        model_name: str | None = None
    ) -> ModelResult:
        """
        Train and evaluate a model on the provided data.
        
        Args:
            csv_file: Path to a CSV file, or a DataFrame
            target_column: Name of the target column
            test_size: Fraction of data for testing
            random_state: Random seed for reproducibility
            save_path: Path to save the trained model (optional)
            model_name: Specific model to use (auto-selects if None)
            
        Returns:
            ModelResult with the trained pipeline and metrics
        """
        X, y = self._prepare_frame(csv_file, target_column)
        self.target_name = target_column
        self._feature_columns = list(X.columns)
        
        # Detect task type
        if self.task_type == "auto":
            detected_type = self._detect_task_type(y)
            print(f"Auto-detected task type: {detected_type}")
        else:
            detected_type = self.task_type
        
        # Encode target for classification
        if detected_type == "classification":
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y.astype(str) if _is_categorical_like(y) else y)
        else:
            self._label_encoder = None
            y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
        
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
            model_name = self._auto_select_model(X_train_orig, y_train_orig, detected_type)
        
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
        
        selected_model = clone(models[model_name])
        self.preprocessor = self._create_preprocessor(X_train_orig)
        
        # Create full pipeline
        self.model = Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", selected_model)
        ])
        self.model.fit(X_train_orig, y_train_orig)
        self.feature_names = self._get_feature_names(self.preprocessor, X_train_orig)
        
        # Evaluate
        train_pred = self.model.predict(X_train_orig)
        test_pred = self.model.predict(X_test_orig)
        
        if detected_type == "regression":
            metrics = ModelMetrics(
                train_r2=r2_score(y_train_orig, train_pred),
                test_r2=r2_score(y_test_orig, test_pred),
                train_mse=mean_squared_error(y_train_orig, train_pred),
                test_mse=mean_squared_error(y_test_orig, test_pred),
                train_mae=mean_absolute_error(y_train_orig, train_pred),
                test_mae=mean_absolute_error(y_test_orig, test_pred)
            )
        else:
            metrics = ModelMetrics(
                train_accuracy=accuracy_score(y_train_orig, train_pred),
                test_accuracy=accuracy_score(y_test_orig, test_pred),
                train_f1=f1_score(y_train_orig, train_pred, average="weighted", zero_division=0),
                test_f1=f1_score(y_test_orig, test_pred, average="weighted", zero_division=0),
                classification_report=classification_report(
                    y_test_orig,
                    test_pred,
                    labels=np.arange(len(self._label_encoder.classes_)),
                    target_names=[str(c) for c in self._label_encoder.classes_],
                    zero_division=0,
                )
            )
        
        # Print metrics
        print(f"\n{'=' * 40}")
        print("Model Evaluation Metrics")
        print("=" * 40)
        for name, value in metrics.to_dict().items():
            if isinstance(value, float):
                print(f"{name}: {value:.4f}")
            elif isinstance(value, str):
                print(f"\n{name}:\n{value}")
        
        # Save model
        if save_path:
            self._save_model(save_path, detected_type)
        
        return ModelResult(
            pipeline=self.model,
            metrics=metrics,
            model_name=model_name,
            feature_names=self.feature_names,
            target_name=self.target_name,
            task_type=detected_type
        )

    def _save_model(self, path: str | Path, task_type: str) -> None:
        """Save the trained model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "pipeline": self.model,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "task_type": task_type,
            "label_encoder": self._label_encoder,
            "feature_columns": self._feature_columns,
            "date_columns": self._date_columns,
        }
        
        joblib.dump(data, path)
        print(f"\nModel saved to {path}")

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
        self._label_encoder = data.get("label_encoder")
        self._feature_columns = data.get("feature_columns", [])
        self._date_columns = data.get("date_columns", [])
        self.preprocessor = self.model.named_steps["preprocessor"]
        
        print(f"Model loaded from {path}")
        return self

    def predict(self, input_data: dict[str, Any] | pd.DataFrame) -> np.ndarray:
        """
        Make predictions with the trained model.
        
        Args:
            input_data: Dictionary or DataFrame of features
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("No model loaded. Call train_and_evaluate() or load_model() first.")
        
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()

        # Apply the same date feature engineering that was used in training
        if self._date_columns:
            df = self._engineer_date_features(df, None, self._date_columns)

        # Align columns with training; missing ones are imputed by the pipeline
        if self._feature_columns:
            for col in self._feature_columns:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[self._feature_columns]
        
        predictions = self.model.predict(df)
        
        # Decode labels for classification
        if self._label_encoder is not None:
            predictions = self._label_encoder.inverse_transform(predictions)
        
        return predictions

    def plot_feature_importance(self, top_n: int = 20) -> None:
        """
        Plot feature importance if available.
        
        Args:
            top_n: Number of top features to display
        """
        if self.model is None:
            raise ValueError("No model loaded.")
        
        model = self.model.named_steps["model"]
        
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()
            if len(importances) != len(self.feature_names):
                print("Feature importance not available for this model.")
                return
        else:
            print("Feature importance not available for this model type.")
            return
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_n]
        
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.barh(
            [self.feature_names[i] if i < len(self.feature_names) else f"Feature {i}" for i in indices[::-1]],
            importances[indices[::-1]]
        )
        plt.xlabel("Importance")
        plt.title("Feature Importance")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        plt.show()

    def compare_models(
        self, 
        csv_file: str | Path | pd.DataFrame, 
        target_column: str, 
        cv: int = 5
    ) -> pd.DataFrame:
        """
        Compare all available models using cross-validation.
        
        Args:
            csv_file: Path to a CSV file, or a DataFrame
            target_column: Name of the target column
            cv: Number of cross-validation folds
            
        Returns:
            DataFrame with model comparison results
        """
        X, y = self._prepare_frame(csv_file, target_column)
        
        # Detect task type
        if self.task_type == "auto":
            detected_type = self._detect_task_type(y)
        else:
            detected_type = self.task_type
        
        if detected_type == "classification":
            y = LabelEncoder().fit_transform(y.astype(str) if _is_categorical_like(y) else y)
        else:
            y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
        
        models = self.regression_models if detected_type == "regression" else self.classification_models
        
        results = []
        for name, model in models.items():
            score = self._evaluate_model(clone(model), X, y, detected_type, cv)
            if np.isfinite(score):
                results.append({"Model": name, "Score": score})
            else:
                results.append({"Model": name, "Score": np.nan, "Error": "evaluation failed"})
        
        comparison_df = pd.DataFrame(results).sort_values(
            "Score", ascending=False, na_position="last"
        )
        print("\nModel Comparison:")
        print(comparison_df.to_string(index=False))
        
        return comparison_df