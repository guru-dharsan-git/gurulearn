"""
Forecaster - predict the next values of a time series.

Sales, demand, footfall, energy load, prices, patient admissions, web
traffic ... any number measured over time. One series or many (pass
``id_column`` to forecast every store / product / ward at once).

Uses lag features with scikit-learn models and picks the best one by
back-testing on the most recent data, so it needs no extra packages.

    >>> fc = Forecaster(horizon=14).fit(df, target="sales", date="day")
    >>> fc.predict()            # next 14 days with 80% / 95% ranges
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from .base import FORMAT_KEY, TYPE_KEY, GuruModel, hybridmethod

_SEASON = {"H": 24, "h": 24, "D": 7, "B": 5, "W": 52, "M": 12, "MS": 12, "ME": 12,
           "Q": 4, "QS": 4, "QE": 4, "Y": 1, "A": 1, "YS": 1, "YE": 1, "T": 60, "min": 60}


def _freq_base(freq: str) -> str:
    base = "".join(ch for ch in str(freq) if ch.isalpha())
    base = base.split("-")[0]
    return base


def _season_length(freq: str) -> int:
    base = _freq_base(freq)
    for key in (base, base[:2], base[:1]):
        if key in _SEASON:
            return _SEASON[key]
    return 1


class Forecaster(GuruModel):
    """Forecast future values of one or many time series.

    Args:
        horizon: How many steps ahead to forecast (e.g. 7 days).
        lags: How many past values each prediction looks at (auto by default).
        models: Names from ``"ridge"``, ``"random_forest"``,
            ``"gradient_boosting"``, ``"seasonal_naive"``, ``"naive"``; an
            estimator; or a dict. ``None`` tries all and keeps the best.
        season_length: Length of the seasonal cycle (auto: 7 for daily
            data, 12 for monthly, 24 for hourly ...).
        verbose: Print progress.
    """

    gurulearn_type = "forecast"

    def __init__(self, horizon: int = 7, lags: int | None = None, models: Any = None,
                 season_length: int | None = None, random_state: int = 42,
                 verbose: bool = True):
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self.lags = lags
        self.models = models
        self.season_length = season_length
        self.random_state = random_state
        self.verbose = verbose
        self.model: Any = None
        self.model_name: str | None = None
        self.model_scores: dict[str, float] = {}
        self.metrics: dict[str, float] = {}
        self.freq: str | None = None
        self.target_name = "y"
        self.date_column = "date"
        self.id_column: str | None = None
        self._series: dict[Any, pd.Series] = {}
        self._scales: dict[Any, float] = {}
        self._ids: list[Any] = []
        self._sigma: float = 0.0
        self._backtest: pd.DataFrame | None = None

    def _log(self, *a: Any) -> None:
        if self.verbose:
            print(*a)

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    @staticmethod
    def _find_date_column(df: pd.DataFrame, target: str) -> str:
        for c in df.columns:
            if c != target and pd.api.types.is_datetime64_any_dtype(df[c]):
                return c
        for c in df.columns:
            if c == target or pd.api.types.is_numeric_dtype(df[c]):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.8:
                return c
        raise ValueError("No date column found; pass date='<column>'")

    def _prepare(self, df: pd.DataFrame, target: str, date: str | None,
                 id_column: str | None, freq: str | None) -> dict[Any, pd.Series]:
        if target not in df.columns:
            raise ValueError(f"Target '{target}' not found. Columns: {list(df.columns)}")
        date = date or self._find_date_column(df, target)
        self.date_column, self.target_name, self.id_column = date, target, id_column
        df = df[[c for c in (date, target, id_column) if c]].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df[date] = pd.to_datetime(df[date], errors="coerce")
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df.dropna(subset=[date])
        groups = df.groupby(id_column, sort=True) if id_column else [(None, df)]

        series: dict[Any, pd.Series] = {}
        for sid, g in groups:
            s = g.groupby(date)[target].sum(min_count=1).sort_index()
            series[sid] = s
        if freq is None:
            freq = self._infer_freq(series)
        self.freq = freq
        out = {}
        for sid, s in series.items():
            s = s.asfreq(freq) if len(s) > 1 else s
            s = s.interpolate(limit_direction="both")
            if s.isna().all():
                continue
            out[sid] = s.astype(float)
        if not out:
            raise ValueError("No usable values in the target column.")
        return out

    @staticmethod
    def _infer_freq(series: dict[Any, pd.Series]) -> str:
        longest = max(series.values(), key=len)
        if len(longest) >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = pd.infer_freq(longest.index)
            if f:
                return getattr(f, "freqstr", f)
        diffs = pd.Series(longest.index).diff().dropna()
        if diffs.empty:
            return "D"
        step = diffs.mode().iloc[0]
        days = step / pd.Timedelta(days=1)
        if days >= 360:
            return "YS"
        if days >= 89:
            return "QS"
        if days >= 28:
            return "MS"
        if days >= 7:
            return "W"
        if days >= 1:
            return "D"
        hours = step / pd.Timedelta(hours=1)
        return "h" if hours >= 1 else "min"

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------
    def _windows(self) -> list[int]:
        w = sorted({3, self._m} | ({2 * self._m} if 2 * self._m <= self._lags else set()))
        return [x for x in w if 1 < x <= self._lags]

    def _calendar(self, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        base = _freq_base(self.freq or "D")
        cal: dict[str, np.ndarray] = {}
        if base in ("h", "H", "T", "min"):
            cal["hour"] = dates.hour.to_numpy()
            cal["dayofweek"] = dates.day_of_week.to_numpy()
        elif base in ("D", "B"):
            cal["dayofweek"] = dates.day_of_week.to_numpy()
            cal["day"] = dates.day.to_numpy()
            cal["month"] = dates.month.to_numpy()
        elif base == "W":
            cal["week"] = dates.isocalendar().week.to_numpy().astype(int)
            cal["month"] = dates.month.to_numpy()
        elif base.startswith(("M", "Q")):
            cal["month"] = dates.month.to_numpy()
        return cal

    def _train_rows(self, scaled: dict[Any, pd.Series]) -> tuple[pd.DataFrame, np.ndarray]:
        frames, ys = [], []
        for k, (sid, s) in enumerate(scaled.items()):
            values = s.to_numpy()
            if len(values) <= self._lags:
                continue
            feats: dict[str, Any] = {}
            ser = pd.Series(values)
            for lag in range(1, self._lags + 1):
                feats[f"lag_{lag}"] = ser.shift(lag)
            for w in self._windows():
                feats[f"mean_{w}"] = ser.shift(1).rolling(w).mean()
            for name, arr in self._calendar(s.index).items():
                feats[name] = arr
            feats["series"] = k
            f = pd.DataFrame(feats).iloc[self._lags:]
            frames.append(f)
            ys.append(values[self._lags:])
        if not frames:
            raise ValueError(
                f"Series are too short: need more than {self._lags} points "
                "(lower lags= or provide more history)."
            )
        return pd.concat(frames, ignore_index=True), np.concatenate(ys)

    def _row(self, history: np.ndarray, date: pd.Timestamp, k: int) -> pd.DataFrame:
        feats: dict[str, Any] = {}
        for lag in range(1, self._lags + 1):
            feats[f"lag_{lag}"] = [history[-lag]]
        for w in self._windows():
            feats[f"mean_{w}"] = [history[-w:].mean()]
        for name, arr in self._calendar(pd.DatetimeIndex([date])).items():
            feats[name] = arr
        feats["series"] = [k]
        return pd.DataFrame(feats)

    # ------------------------------------------------------------------
    def _candidates(self) -> dict[str, Any]:
        rs = self.random_state
        builtin = {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                   random_state=rs, n_jobs=-1),
            "gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                               random_state=rs),
            "seasonal_naive": "seasonal_naive",
            "naive": "naive",
        }
        m = self.models
        if m is None:
            return builtin
        if isinstance(m, str):
            m = [m]
        if isinstance(m, dict):
            return dict(m)
        if hasattr(m, "fit"):
            return {type(m).__name__.lower(): m}
        out = {}
        for item in m:
            if isinstance(item, str):
                if item not in builtin:
                    raise ValueError(f"Unknown model {item!r}. Built-in: {list(builtin)}")
                out[item] = builtin[item]
            else:
                out[type(item).__name__.lower()] = item
        return out

    def _forecast(self, model: Any, scaled: dict[Any, pd.Series], steps: int) -> dict[Any, np.ndarray]:
        out = {}
        for k, (sid, s) in enumerate(scaled.items()):
            hist = s.to_numpy().copy()
            dates = pd.date_range(s.index[-1], periods=steps + 1, freq=self.freq)[1:]
            preds = []
            for d in dates:
                if isinstance(model, str):
                    if model == "naive":
                        p = hist[-1]
                    else:
                        m = self._m if len(hist) >= self._m else 1
                        p = hist[-m]
                else:
                    if len(hist) < self._lags:
                        p = hist[-1]
                    else:
                        p = float(model.predict(self._row(hist, d, k))[0])
                preds.append(p)
                hist = np.append(hist, p)
            out[sid] = np.asarray(preds)
        return out

    def _fit_model(self, est: Any, scaled: dict[Any, pd.Series]) -> Any:
        if isinstance(est, str):
            return est
        X, y = self._train_rows(scaled)
        model = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
        return model

    def _scale(self, series: dict[Any, pd.Series]) -> dict[Any, pd.Series]:
        return {sid: s / self._scales[sid] for sid, s in series.items()}

    def fit(self, data: Any, target: str | None = None, date: str | None = None,
            id_column: str | None = None, freq: str | None = None) -> "Forecaster":
        """Learn from history.

        Args:
            data: DataFrame or file with a date column and a numeric column
                (or a pandas Series with a DatetimeIndex).
            target: The column to forecast.
            date: The date/time column (auto-detected).
            id_column: Column naming each series (store, product ...) to
                forecast many series with one model.
            freq: Pandas frequency such as ``"D"``, ``"W"``, ``"MS"``, ``"h"``
                (auto-detected).
        """
        if isinstance(data, pd.Series):
            data = data.rename(target or data.name or "y").rename_axis(date or "date").reset_index()
            target = data.columns[1]
        from .io import read

        df = read(data)
        if target is None:
            numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != id_column]
            if len(numeric) != 1:
                raise ValueError("Pass target='<column to forecast>'")
            target = numeric[0]
        series = self._prepare(df, target, date, id_column, freq)
        self._m = self.season_length or _season_length(self.freq)
        shortest = min(len(s) for s in series.values())
        default_lags = max(self._m, 3) if self._m > 1 else 7
        self._lags = int(self.lags or min(default_lags, max(1, (shortest - self.horizon) // 3)))
        self._lags = max(1, self._lags)
        self._log(f"Frequency: {self.freq}, season length: {self._m}, lags: {self._lags}, "
                  f"series: {len(series)}")

        # Back-test on the last `horizon` points of every series
        train = {sid: s.iloc[:-self.horizon] for sid, s in series.items()
                 if len(s) > self.horizon + self._lags + 2}
        candidates = self._candidates()
        best = None
        if train and len(candidates) > 1:
            self._scales = {sid: (float(np.nanmean(np.abs(s))) or 1.0) for sid, s in train.items()}
            scaled_train = self._scale(train)
            truth = {sid: series[sid].iloc[-self.horizon:].to_numpy() for sid in train}
            self._log(f"Back-testing on the last {self.horizon} steps...")
            for name, est in candidates.items():
                try:
                    model = self._fit_model(est, scaled_train)
                    fc = self._forecast(model, scaled_train, self.horizon)
                    errs = np.concatenate([fc[sid] * self._scales[sid] - truth[sid] for sid in train])
                    mae = float(np.mean(np.abs(errs)))
                    self.model_scores[name] = mae
                    self._log(f"  {name}: MAE {mae:.4f}")
                except Exception as e:
                    self._log(f"  {name}: failed ({e})")
            if self.model_scores:
                best = min(self.model_scores, key=self.model_scores.get)
                model = self._fit_model(candidates[best], scaled_train)
                fc = self._forecast(model, scaled_train, self.horizon)
                rows = []
                for sid in train:
                    idx = series[sid].index[-self.horizon:]
                    pred = fc[sid] * self._scales[sid]
                    for d, a, p in zip(idx, truth[sid], pred):
                        rows.append({"series": sid, "date": d, "actual": a, "forecast": p})
                self._backtest = pd.DataFrame(rows)
                err = self._backtest["actual"] - self._backtest["forecast"]
                actual = self._backtest["actual"].replace(0, np.nan).abs()
                self.metrics = {
                    "backtest_mae": float(err.abs().mean()),
                    "backtest_rmse": float(np.sqrt((err ** 2).mean())),
                    "backtest_mape": float((err.abs() / actual).mean() * 100) if actual.notna().any() else float("nan"),
                }
                # Scale-free spread of errors, used for prediction ranges
                rel = err / self._backtest["series"].map(self._scales)
                self._sigma = float(np.nanstd(rel)) if len(rel) > 1 else 0.0
        self.model_name = best or next(iter(candidates))
        self._log(f"Selected model: {self.model_name}")

        # Refit on everything
        self._series = series
        self._ids = list(series)
        self._scales = {sid: (float(np.nanmean(np.abs(s))) or 1.0) for sid, s in series.items()}
        self.model = self._fit_model(candidates[self.model_name], self._scale(series))
        return self

    def predict(self, horizon: int | None = None, series: Any = None) -> pd.DataFrame:
        """Forecast the next ``horizon`` steps (default: the one set at init).

        Returns a DataFrame with the date, forecast and 80% / 95% ranges
        (and the series id when forecasting several series).
        """
        if self.model is None:
            raise ValueError("Fit or load the model first.")
        if isinstance(horizon, (pd.DataFrame, dict)):  # predict(df) from generic callers
            horizon = None
        steps = int(horizon or self.horizon)
        ids = self._ids if series is None else [series] if not isinstance(series, list) else series
        scaled = {sid: self._series[sid] / self._scales[sid] for sid in ids}
        fc = self._forecast(self.model, scaled, steps)
        rows = []
        for sid in ids:
            s = self._series[sid]
            dates = pd.date_range(s.index[-1], periods=steps + 1, freq=self.freq)[1:]
            scale = self._scales[sid]
            for h, (d, p) in enumerate(zip(dates, fc[sid]), start=1):
                spread = self._sigma * scale * np.sqrt(h / max(1, self.horizon) * 1.0 + 0.5)
                row = {self.date_column: d, "forecast": float(p * scale),
                       "lower_80": float(p * scale - 1.2816 * spread),
                       "upper_80": float(p * scale + 1.2816 * spread),
                       "lower_95": float(p * scale - 1.96 * spread),
                       "upper_95": float(p * scale + 1.96 * spread)}
                if self.id_column:
                    row = {self.id_column: sid, **row}
                rows.append(row)
        return pd.DataFrame(rows)

    def evaluate(self, data: Any = None, target: str | None = None) -> dict[str, Any]:
        """Back-test errors (MAE, RMSE, MAPE %) from training, or on new data.

        With ``data``, the model forecasts from the end of its training data
        and is compared with the actual values in ``data``.
        """
        if data is None:
            return dict(self.metrics)
        from .io import read

        df = read(data)
        target = target or self.target_name
        actual = self._prepare(df, target, self.date_column, self.id_column, self.freq)
        last = max(len(s) for s in actual.values())
        fc = self.predict(horizon=last)
        err = []
        for sid, s in actual.items():
            f = fc if self.id_column is None else fc[fc[self.id_column] == sid]
            f = f.set_index(self.date_column)["forecast"]
            joined = pd.concat([s.rename("a"), f.rename("f")], axis=1).dropna()
            err.extend((joined["a"] - joined["f"]).tolist())
        err = np.asarray(err)
        if not len(err):
            raise ValueError("No overlapping dates between the forecast and data.")
        return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                "n_points": int(len(err))}

    def plot(self, horizon: int | None = None, series: Any = None, history: int = 100,
             save_path: str | Path | None = None, show: bool = True):
        """Plot recent history and the forecast with its 80% range."""
        import matplotlib.pyplot as plt

        sid = series if series is not None else self._ids[0]
        fc = self.predict(horizon, series=sid)
        s = self._series[sid].iloc[-history:]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(s.index, s.values, label="history")
        ax.plot(fc[self.date_column], fc["forecast"], label="forecast")
        ax.fill_between(fc[self.date_column], fc["lower_80"], fc["upper_80"], alpha=0.25,
                        label="80% range")
        ax.set_title(f"{self.target_name}" + (f" — {sid}" if sid is not None else ""))
        ax.legend()
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        return fig

    # ------------------------------------------------------------------
    def input_schema(self) -> list[dict[str, Any]]:
        schema = [{"name": "horizon", "type": "number", "default": self.horizon, "min": 1,
                   "max": max(365, self.horizon)}]
        if self.id_column:
            schema.append({"name": "series", "type": "category",
                           "choices": [str(i) for i in self._ids]})
        return schema

    def summary(self) -> dict[str, Any]:
        return {"type": self.gurulearn_type, "model": self.model_name, "target": self.target_name,
                "date": self.date_column, "freq": self.freq, "horizon": self.horizon,
                "series": len(self._ids), "model_scores": dict(self.model_scores),
                "metrics": dict(self.metrics)}

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise ValueError("Nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items()}
        joblib.dump({TYPE_KEY: self.gurulearn_type, FORMAT_KEY: 1, "state": state}, path)
        self._log(f"Model saved to {path}")
        return path

    @hybridmethod
    def load(cls, path: str | Path) -> "Forecaster":  # type: ignore[misc]
        data = joblib.load(path)
        if data.get(TYPE_KEY) != "forecast":
            raise ValueError(f"{path} is not a Forecaster file")
        obj = cls.__new__(cls)
        obj.__dict__.update(data["state"])
        obj.verbose = False
        return obj
