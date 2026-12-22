"""
Data Doctor: find the problems in a dataset *before* you train on it.

Most failed or misleading models are caused by the data, not the algorithm:
a column that secretly contains the answer (target leakage), ID columns,
duplicated rows, numbers stored as text, "?" used for missing values, a test
set that looks nothing like the training set, a class with 3 examples.
``gurulearn.check`` looks for all of these in one call, explains each one in
plain words, scores the dataset's health and can fix the safe ones for you.

    >>> import gurulearn as gl
    >>> checkup = gl.check("patients.csv", target="readmitted")
    >>> checkup                      # readable summary, sorted by severity
    >>> clean = checkup.fix()        # DataFrame with the safe fixes applied
    >>> checkup.report("data_checkup.html")
    >>> gl.check(train_df, target="y", test=test_df)   # also checks drift and overlap

Only pandas, NumPy, SciPy and scikit-learn are needed (all core dependencies).
"""

from __future__ import annotations

import datetime as _dt
import html
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEVERITIES = ("critical", "warning", "info")
_PENALTY = {"critical": 20, "warning": 6, "info": 1}
_ICON = {"critical": "✖", "warning": "!", "info": "i"}

_PLACEHOLDERS = {"?", "??", "-", "--", "na", "n/a", "nan", "null", "nil", "missing",
                 "#n/a", "#na", "", "undefined", "not available"}
# ("none" is left out on purpose: it is often a real category, e.g. symptoms = none)
_SENTINELS = (-999, -9999, -99999, 999, 9999, 99999, 999999)
_ID_NAME = re.compile(
    r"(^|[_\s\-.])(id|uuid|guid|key|index|idx|row|record)([_\s\-.]|$)|^unnamed: \d+$", re.I)
_ID_CAMEL = re.compile(r"[a-z]I[Dd]$")   # customerID, orderId (but not "paid")


def is_id_name(name: Any) -> bool:
    """True for column names such as ``id``, ``patient_id`` or ``customerID``."""
    return bool(_ID_NAME.search(str(name)) or _ID_CAMEL.search(str(name)))


@dataclass
class Issue:
    """One problem found in the data."""

    severity: str            # "critical", "warning" or "info"
    check: str               # short machine name, e.g. "target_leakage"
    message: str             # what is wrong, in plain words
    advice: str              # what to do about it
    columns: list[str] = field(default_factory=list)
    fixable: bool = False    # can DataCheckup.fix() repair it automatically?
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        cols = f" [{', '.join(map(str, self.columns[:6]))}{' …' if len(self.columns) > 6 else ''}]" \
            if self.columns else ""
        fix = "  (auto-fixable)" if self.fixable else ""
        return f"{_ICON[self.severity]} {self.severity.upper():8s} {self.message}{cols}\n" \
               f"             -> {self.advice}{fix}"


# --------------------------------------------------------------------- helpers
def _score(issues: list[Issue]) -> int:
    return int(max(0, 100 - sum(_PENALTY[i.severity] for i in issues)))


def _is_text(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype))


def _clean_number_text(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip()
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)          # (12) -> -12
    t = t.str.replace(r"[,\s$€£₹¥%]", "", regex=True)
    return pd.to_numeric(t, errors="coerce")


def _placeholder_mask(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(_PLACEHOLDERS) & s.notna()


def _infer_task(y: pd.Series) -> str:
    y = y.dropna()
    if pd.api.types.is_bool_dtype(y) or _is_text(y) or isinstance(y.dtype, pd.CategoricalDtype):
        return "classification"
    n = y.nunique()
    if pd.api.types.is_integer_dtype(y) or (pd.api.types.is_float_dtype(y) and
                                             np.allclose(y, np.round(y))):
        return "classification" if n <= 10 or (n <= 20 and n / len(y) < 0.05) else "regression"
    return "regression"


def _looks_like_dates(s: pd.Series) -> bool:
    sample = s.dropna().astype(str).str.strip()
    sample = sample[sample != ""].head(300)
    if len(sample) < 5 or not sample.str.contains(r"\d", regex=True).all():
        return False
    if sample.str.fullmatch(r"[-+]?\d+(\.\d+)?").mean() > 0.5:   # plain numbers, not dates
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.9


def _to_dates(s: pd.Series) -> pd.Series:
    """Parse text dates, choosing day-first (31/12/2024) or month-first by what fits."""
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dayfirst in (False, True):
            try:
                d = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)
            except (TypeError, ValueError):
                d = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
            if best is None or d.notna().sum() > best.notna().sum():
                best = d
    return best


def _single_feature_power(x: pd.Series, y: pd.Series, task: str, seed: int) -> float:
    """Cross-validated score of a small tree that sees only this one column."""
    from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        v = pd.to_numeric(x, errors="coerce").astype(float)
        X = np.c_[v.fillna(v.median() if v.notna().any() else 0).to_numpy(), v.isna().to_numpy()]
    else:
        X = pd.factorize(x.astype(str))[0].reshape(-1, 1)
    if task == "classification":
        counts = y.value_counts()
        folds = int(min(3, counts.min()))
        if folds < 2:
            return float("nan")
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=2, random_state=seed)
        scoring = "balanced_accuracy"
    else:
        cv = KFold(3, shuffle=True, random_state=seed)
        model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=2, random_state=seed)
        scoring = "r2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring=scoring)))


# --------------------------------------------------------------------- result
class DataCheckError(ValueError):
    """Raised by :meth:`DataCheckup.raise_if_bad`. The checkup is in ``.checkup``."""

    def __init__(self, message: str, checkup: "DataCheckup"):
        super().__init__(message)
        self.checkup = checkup


class DataCheckup:
    """Result of :func:`check`: a list of :class:`Issue` plus helpers."""

    def __init__(self, data: pd.DataFrame, target: str | None, task: str | None,
                 issues: list[Issue], profile: dict[str, Any], test: pd.DataFrame | None = None):
        self.data = data
        self.target = target
        self.task = task
        self.test = test
        order = {s: i for i, s in enumerate(SEVERITIES)}
        self.issues = sorted(issues, key=lambda i: order[i.severity])
        self.profile = profile
        self.fixes_applied: list[str] = []

    # ---- summary
    @property
    def score(self) -> int:
        """Data health from 0 (unusable) to 100 (no problems found)."""
        return _score(self.issues)

    @property
    def grade(self) -> str:
        s = self.score
        return "A" if s >= 90 else "B" if s >= 75 else "C" if s >= 60 else "D" if s >= 40 else "F"

    @property
    def ok(self) -> bool:
        """True when nothing critical was found."""
        return not any(i.severity == "critical" for i in self.issues)

    def failures(self, fail_on: str = "critical", min_score: int | None = None,
                 ignore: Any = ()) -> list[str]:
        """Why this data should not pass, as messages. Empty when it is fine.

        Args:
            fail_on: ``"critical"``, ``"warning"`` (also fails on critical),
                ``"info"`` (anything) or ``"never"`` (only ``min_score`` counts).
            min_score: also fail when the health score is below this.
            ignore: check names to accept, e.g. ``["id_column"]``.
        """
        if fail_on not in (*SEVERITIES, "never"):
            raise ValueError(f"fail_on must be one of {(*SEVERITIES, 'never')}")
        ignore = set(ignore)
        levels = () if fail_on == "never" else SEVERITIES[: SEVERITIES.index(fail_on) + 1]
        kept = [i for i in self.issues if i.check not in ignore]
        out = [f"{i.check}: {i.message}" + (f" [{', '.join(i.columns[:6])}]" if i.columns else "")
               for i in kept if i.severity in levels]
        if min_score is not None:
            score = _score(kept)
            if score < min_score:
                out.append(f"min_score: health score {score} is below {min_score}")
        return out

    def raise_if_bad(self, fail_on: str = "critical", min_score: int | None = None,
                     ignore: Any = ()) -> "DataCheckup":
        """Raise :class:`DataCheckError` when the data has problems (for tests and pipelines).

            >>> gl.check(df, target="churn").raise_if_bad(min_score=70)
        """
        problems = self.failures(fail_on, min_score, ignore)
        if problems:
            raise DataCheckError("Data check failed:\n" + "\n".join(f"  - {p}" for p in problems), self)
        return self

    def by_severity(self, severity: str) -> list[Issue]:
        return [i for i in self.issues if i.severity == severity]

    def to_frame(self) -> pd.DataFrame:
        rows = [{**asdict(i), "columns": ", ".join(map(str, i.columns))} for i in self.issues]
        return pd.DataFrame(rows, columns=["severity", "check", "message", "advice",
                                           "columns", "fixable", "details"])

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "grade": self.grade, "target": self.target, "task": self.task,
                "profile": self.profile, "issues": [asdict(i) for i in self.issues]}

    def summary(self) -> dict[str, Any]:
        return {"type": "data_checkup", "score": self.score, "grade": self.grade,
                **{s: len(self.by_severity(s)) for s in SEVERITIES}}

    def __str__(self) -> str:
        p = self.profile
        head = (f"Data checkup: {p['rows']:,} rows x {p['columns']} columns"
                + (f", target '{self.target}' ({self.task})" if self.target else "")
                + f"\nHealth score: {self.score}/100 (grade {self.grade})  "
                + "  ".join(f"{len(self.by_severity(s))} {s}" for s in SEVERITIES))
        if not self.issues:
            return head + "\nNo problems found. Ready to train."
        body = "\n".join(str(i) for i in self.issues)
        n_fix = sum(i.fixable for i in self.issues)
        tail = f"\n\n{n_fix} issue(s) can be fixed automatically: clean = checkup.fix()" if n_fix else ""
        return f"{head}\n\n{body}{tail}"

    __repr__ = __str__

    def show(self) -> None:
        print(self)

    # ---- fixing
    def fix(self, *, drop_leaky: bool = True, drop_duplicates: bool = True,
            exclude: list[str] | None = None) -> pd.DataFrame:
        """Return a copy of the data with every auto-fixable issue repaired.

        Safe repairs only: placeholders and sentinel numbers become missing
        values, numbers/dates stored as text are converted (dates become
        year/month/day/weekday columns), inconsistent category spellings are
        merged, and ID, constant, almost-empty, duplicate and (when
        *drop_leaky*) leaking columns/rows are removed. Missing values are
        left for the model to handle. Pass check names in *exclude* to skip
        some repairs. The list of what was done is in ``fixes_applied``.
        """
        exclude = set(exclude or [])
        df = self.data.copy()
        done: list[str] = []
        drop_cols: list[str] = []
        for issue in self.issues:
            if not issue.fixable or issue.check in exclude:
                continue
            c = issue.check
            if c == "placeholder_missing":
                for col in issue.columns:
                    if col in df:
                        df[col] = df[col].mask(_placeholder_mask(df[col]))
                done.append(f"placeholders -> missing in {issue.columns}")
            elif c == "sentinel_values":
                for col, vals in issue.details.get("values", {}).items():
                    if col in df:
                        df[col] = df[col].mask(df[col].isin(vals))
                done.append(f"sentinel numbers -> missing in {issue.columns}")
            elif c == "inconsistent_categories":
                for col in issue.columns:
                    if col in df:
                        s = df[col]
                        raw = s[s.notna()].astype(str)
                        key = s.astype(str).str.strip().str.lower()
                        # canonical spelling: prefer values without stray spaces, then the most common
                        counts = raw.value_counts()
                        best = sorted(counts.index, key=lambda v: (v != v.strip(), -counts[v]))
                        canon: dict[str, str] = {}
                        for v in best:
                            canon.setdefault(v.strip().lower(), v.strip())
                        df[col] = key.map(canon).where(s.notna())
                done.append(f"merged category spellings in {issue.columns}")
            elif c == "numbers_as_text":
                for col in issue.columns:
                    if col in df:
                        df[col] = _clean_number_text(df[col].mask(_placeholder_mask(df[col])))
                done.append(f"converted text to numbers in {issue.columns}")
            elif c == "dates_as_text":
                for col in issue.columns:
                    if col in df and col != self.target:
                        d = _to_dates(df[col])
                        df[f"{col}_year"] = d.dt.year
                        df[f"{col}_month"] = d.dt.month
                        df[f"{col}_day"] = d.dt.day
                        df[f"{col}_weekday"] = d.dt.day_of_week
                        drop_cols.append(col)
                done.append(f"expanded dates into year/month/day/weekday: {issue.columns}")
            elif c == "target_leakage" and not drop_leaky:
                continue
            elif c in {"id_column", "constant_column", "mostly_missing", "target_leakage",
                       "redundant_feature"}:
                drop_cols.extend(col for col in issue.columns if col != self.target)
                done.append(f"dropped {c.replace('_', ' ')}: {issue.columns}")
            elif c == "missing_target" and self.target in df:
                df = df[df[self.target].notna()]
                done.append(f"dropped {issue.details.get('count', '')} rows with no target value")
        if drop_duplicates and "duplicate_rows" not in exclude and \
                any(i.check == "duplicate_rows" for i in self.issues):
            before = len(df)
            df = df.drop_duplicates()
            done.append(f"dropped {before - len(df)} duplicate rows")
        df = df.drop(columns=[c for c in dict.fromkeys(drop_cols) if c in df])
        self.fixes_applied = done
        return df.reset_index(drop=True)

    # ---- reports
    def _html_body(self) -> str:
        e = html.escape
        p = self.profile
        colors = {"critical": "#d1453b", "warning": "#c98a12", "info": "#5b6475"}
        cards = {"Health score": f"{self.score}/100", "Grade": self.grade, "Rows": f"{p['rows']:,}",
                 "Columns": p["columns"], **{s.title(): len(self.by_severity(s)) for s in SEVERITIES}}
        out = ['<div class="cards">'] + [
            f'<div class="card"><div class="k">{e(str(k))}</div><div class="v">{e(str(v))}</div></div>'
            for k, v in cards.items()] + ["</div>"]
        if self.issues:
            out.append("<h2>Issues</h2><table><tr><th></th><th>Problem</th><th>What to do</th>"
                       "<th>Columns</th></tr>")
            for i in self.issues:
                fix = " <i>(auto-fixable)</i>" if i.fixable else ""
                out.append(
                    f'<tr><td style="color:{colors[i.severity]};font-weight:600">{i.severity}</td>'
                    f"<td>{e(i.message)}</td><td>{e(i.advice)}{fix}</td>"
                    f"<td>{e(', '.join(map(str, i.columns[:12])))}</td></tr>")
            out.append("</table>")
        else:
            out.append("<p>No problems found. Ready to train.</p>")
        out.append("<h2>Columns</h2><table><tr><th>Column</th><th>Type</th><th>Missing</th>"
                   "<th>Unique</th><th>Example</th></tr>")
        for c in p["column_profile"]:
            out.append(f"<tr><td>{e(str(c['column']))}</td><td>{e(c['type'])}</td>"
                       f"<td>{c['missing_pct']:.1f}%</td><td>{c['unique']:,}</td>"
                       f"<td>{e(str(c['example'])[:40])}</td></tr>")
        out.append("</table>")
        if any(i.fixable for i in self.issues):
            out.append("<h2>Fix it</h2><pre>clean = gl.check(data"
                       + (f", target={self.target!r}" if self.target else "")
                       + ").fix()\nmodel = gl.auto(clean"
                       + (f", target={self.target!r}" if self.target else "") + ")</pre>")
        return "".join(out)

    def _repr_html_(self) -> str:
        return f"<div>{self._html_body()}</div>"

    def report(self, path: str | Path = "data_checkup.html", title: str | None = None) -> Path:
        """Write a self-contained HTML report and return its path."""
        from . import __version__
        from .report import _CSS

        title = title or "Data checkup" + (f": {self.target}" if self.target else "")
        now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
               f'<meta name="viewport" content="width=device-width,initial-scale=1">'
               f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body><main>"
               f"<h1>{html.escape(title)}</h1>{self._html_body()}"
               f"<footer>Generated {now} with gurulearn {__version__}</footer></main></body></html>")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc, encoding="utf-8")
        return path

    to_html = report


# --------------------------------------------------------------------- checker
class DataDoctor:
    """Configurable data checker. Most people just call :func:`check`.

    Args:
        sample_size: rows used for the slower checks (leakage, dates).
        leakage_threshold: single-column score (balanced accuracy or R²) at
            which a column is reported as leaking the target.
        max_leakage_columns: skip the leakage scan beyond this many columns.
        random_state: seed for sampling and cross-validation.
    """

    def __init__(self, sample_size: int = 10_000, leakage_threshold: float = 0.98,
                 max_leakage_columns: int = 300, random_state: int = 42):
        self.sample_size = sample_size
        self.leakage_threshold = leakage_threshold
        self.max_leakage_columns = max_leakage_columns
        self.random_state = random_state

    def check(self, data: Any, target: str | None = None, *, test: Any = None,
              task: str | None = None, verbose: bool = False) -> DataCheckup:
        from .io import read

        df = read(data).reset_index(drop=True)
        df.columns = [str(c) for c in df.columns]
        if target is not None and target not in df.columns:
            raise KeyError(f"target {target!r} is not a column. Columns: {list(df.columns)[:30]}")
        test_df = None
        if test is not None:
            test_df = read(test).reset_index(drop=True)
            test_df.columns = [str(c) for c in test_df.columns]
        if target is not None and task is None and df[target].notna().any():
            task = _infer_task(df[target])
        self._issues: list[Issue] = []
        self._df, self._target, self._task = df, target, task
        features = [c for c in df.columns if c != target]
        self._features = features

        steps = [self._check_size, self._check_duplicates, self._check_columns,
                 self._check_target, self._check_correlation, self._check_leakage]
        if test_df is not None:
            steps.append(lambda: self._check_test(test_df))
        for step in steps:
            try:
                step()
            except Exception as exc:  # a check must never stop the others
                if verbose:
                    print(f"check {getattr(step, '__name__', step)} skipped: {exc}")
        result = DataCheckup(df, target, task, self._issues, self._profile(df), test_df)
        if verbose:
            print(result)
        return result

    # -- utilities
    def _add(self, severity, check, message, advice, columns=(), fixable=False, **details):
        self._issues.append(Issue(severity, check, message, advice, [str(c) for c in columns],
                                  fixable, details))

    def _sample(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.sample(self.sample_size, random_state=self.random_state) \
            if len(df) > self.sample_size else df

    def _profile(self, df: pd.DataFrame) -> dict[str, Any]:
        cols = []
        for c in df.columns:
            s = df[c]
            nn = s.dropna()
            cols.append({"column": c, "type": str(s.dtype), "missing_pct": float(s.isna().mean() * 100),
                         "unique": int(nn.nunique()), "example": nn.iloc[0] if len(nn) else ""})
        return {"rows": len(df), "columns": df.shape[1],
                "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
                "missing_cells_pct": round(float(df.isna().mean().mean() * 100), 2) if df.size else 0.0,
                "column_profile": cols}

    # -- checks
    def _check_size(self):
        n, k = len(self._df), len(self._features)
        if n == 0:
            self._add("critical", "empty", "The dataset has no rows.", "Check the file and its delimiter.")
        elif n < 30:
            self._add("critical", "too_small", f"Only {n} rows: too few to train and test a model reliably.",
                      "Collect more data (aim for hundreds of rows), or use gl.datasets to practise.")
        elif n < 200:
            self._add("warning", "small", f"Only {n} rows: scores will vary a lot between runs.",
                      "Use cross-validation and keep the model simple.")
        if n and k > n:
            self._add("warning", "wide", f"More columns ({k}) than rows ({n}): models will overfit easily.",
                      "Drop columns you don't need or collect more rows.")

    def _check_duplicates(self):
        df = self._df
        try:
            dup = int(df.duplicated().sum())
        except TypeError:  # unhashable cells (lists, dicts)
            return
        if dup:
            pct = dup / len(df) * 100
            self._add("warning" if pct >= 1 else "info", "duplicate_rows",
                      f"{dup:,} duplicate rows ({pct:.1f}%). They inflate test scores when copies land "
                      "in both the training and the test split.", "Drop them.", fixable=True, count=dup)
        if self._target and self._features:
            sub = df[self._features + [self._target]].dropna(subset=[self._target])
            conflicts = sub.groupby(self._features, dropna=False)[self._target].nunique()
            n_conf = int((conflicts > 1).sum())
            if n_conf:
                self._add("warning", "conflicting_labels",
                          f"{n_conf:,} groups of identical rows have different '{self._target}' values.",
                          "Check for labelling mistakes, or add the column that explains the difference.",
                          [self._target], count=n_conf)

    def _check_columns(self):
        df, n = self._df, len(self._df)
        if n == 0:
            return
        placeholders, sentinels, sent_vals, num_text, date_text = [], [], {}, [], []
        incons, high_card, free_text, mixed = [], [], [], []
        for c in df.columns:
            s = df[c]
            nn = s.dropna()
            if c == self._target:
                if _is_text(s) and _placeholder_mask(s).any():
                    placeholders.append(c)
                continue
            miss = s.isna().mean()
            uniq = nn.nunique() if len(nn) else 0
            if miss >= 0.6:
                self._add("warning", "mostly_missing", f"'{c}' is {miss:.0%} empty.",
                          "Drop it (or add a 'was missing' flag if missingness itself matters).",
                          [c], fixable=miss >= 0.95, missing=float(miss))
            elif miss > 0:
                pass  # summarised below
            if uniq <= 1:
                self._add("warning", "constant_column", f"'{c}' has a single value: it carries no information.",
                          "Drop it.", [c], fixable=True)
                continue
            top = nn.value_counts(normalize=True).iloc[0]
            if top >= 0.995 and n >= 200:
                self._add("info", "near_constant", f"'{c}' has the same value in {top:.1%} of rows.",
                          "Usually safe to drop.", [c])
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                hits = {v: int((nn == v).sum()) for v in _SENTINELS}
                hits = {v: k for v, k in hits.items() if k >= 2 and (v == nn.min() or v == nn.max())
                        and k / len(nn) >= 0.002}
                if hits and len(nn) > 20:
                    sentinels.append(c)
                    sent_vals[c] = list(hits)
            is_int = pd.api.types.is_integer_dtype(s)
            if (uniq >= 0.98 * n and n >= 20 and (is_int or _is_text(s))) or \
                    (uniq == n and is_id_name(c)):
                avg_len = nn.astype(str).str.len().mean() if _is_text(s) else 0
                spaces = nn.astype(str).str.contains(" ").mean() if _is_text(s) else 0
                head = nn.head(2000)
                if _is_text(s) and (_clean_number_text(head).notna().mean() >= 0.9
                                    or _looks_like_dates(head)):
                    pass  # numbers or dates stored as text: handled below
                elif _is_text(s) and avg_len > 25 and spaces > 0.5:
                    free_text.append(c)
                elif is_id_name(c) or _is_text(s) or \
                        (is_int and nn.is_monotonic_increasing or
                         (is_int and nn.max() - nn.min() + 1 == len(nn))):
                    self._add("warning", "id_column",
                              f"'{c}' looks like an ID (a different value on every row).",
                              "Drop it: a model can memorise IDs but they never generalise.", [c], fixable=True)
                    continue
            if not _is_text(s):
                continue
            ph = _placeholder_mask(s)
            if ph.any():
                placeholders.append(c)
            sample = nn[~_placeholder_mask(nn)]
            if not len(sample):
                continue
            sample_s = sample.sample(min(len(sample), 2000), random_state=self.random_state)
            types = sample_s.map(type).value_counts()
            if len(types) > 1:
                mixed.append(c)
            num = _clean_number_text(sample_s)
            if num.notna().mean() >= 0.9:
                num_text.append(c)
                continue
            if _looks_like_dates(sample_s):
                date_text.append(c)
                continue
            key = sample.astype(str).str.strip().str.lower()
            if key.nunique() < sample.astype(str).nunique():
                incons.append(c)
            if c in free_text:
                continue
            avg_len = sample_s.astype(str).str.len().mean()
            if avg_len > 40 and sample_s.astype(str).str.contains(" ").mean() > 0.5:
                free_text.append(c)
            elif uniq > 50 and uniq / max(len(nn), 1) > 0.5:
                high_card.append(c)
        if placeholders:
            self._add("warning", "placeholder_missing",
                      "Missing values are written as text such as '?', 'NA' or '-', so they look like real "
                      "categories.", "Turn them into real missing values.", placeholders, fixable=True)
        if sentinels:
            self._add("warning", "sentinel_values",
                      "Numbers like -999 or 9999 look like codes for 'unknown' and will distort the model.",
                      "Turn them into missing values.", sentinels, fixable=True, values=sent_vals)
        if num_text:
            self._add("warning", "numbers_as_text",
                      "Numbers are stored as text (commas, currency signs or stray words), so the model "
                      "treats them as categories.", "Convert them to numbers.", num_text, fixable=True)
        if date_text:
            self._add("info", "dates_as_text", "Dates are stored as text.",
                      "Convert them into year / month / day / weekday columns.", date_text, fixable=True)
        if incons:
            self._add("warning", "inconsistent_categories",
                      "The same category is spelled in different ways (case or extra spaces, e.g. 'Yes' vs "
                      "'yes ').", "Merge the spellings.", incons, fixable=True)
        if mixed:
            self._add("info", "mixed_types", "Columns mix different Python types (e.g. numbers and strings).",
                      "Make each column one type.", mixed)
        if high_card:
            self._add("info", "high_cardinality",
                      "Text columns with very many distinct values: one-hot encoding them creates huge, "
                      "sparse tables.", "Group rare values into 'other', or drop them.", high_card)
        if free_text:
            self._add("info", "free_text",
                      "Free-text columns (sentences). Tabular models can't read them directly.",
                      "Use gl.TextClassifier on them, or drop them for the table model.", free_text)
        missing = df[self._features].isna().mean() if self._features else pd.Series(dtype=float)
        some = missing[(missing > 0) & (missing < 0.6)]
        if len(some):
            self._add("info", "missing_values",
                      f"{len(some)} column(s) have some missing values (up to {some.max():.0%}).",
                      "Fine for gurulearn models, which fill them in. Check they are missing at random.",
                      list(some.sort_values(ascending=False).index))

    def _check_target(self):
        t = self._target
        if not t:
            return
        y = self._df[t]
        n_miss = int(y.isna().sum())
        if n_miss:
            self._add("warning", "missing_target", f"{n_miss:,} rows have no '{t}' value and can't be used for training.",
                      "Drop those rows (or predict them later with the trained model).", [t], fixable=True,
                      count=n_miss)
        y = y.dropna()
        if y.nunique() <= 1:
            self._add("critical", "constant_target", f"'{t}' has only one value: there is nothing to learn.",
                      "Check you picked the right target column.", [t])
            return
        if self._task == "classification":
            counts = y.astype(str).value_counts()
            ratio = counts.iloc[-1] / counts.iloc[0]
            rare = counts[counts < 10]
            if (counts < 2).any():
                self._add("critical", "singleton_class",
                          f"{int((counts < 2).sum())} class(es) of '{t}' appear only once; the data can't be "
                          "split into train and test.", "Merge or remove the rare classes, or collect more examples.",
                          [t], classes=list(counts[counts < 2].index[:20]))
            elif len(rare):
                self._add("warning", "rare_classes", f"{len(rare)} class(es) of '{t}' have fewer than 10 examples.",
                          "Collect more examples or merge them into an 'other' class.", [t],
                          classes=list(rare.index[:20]))
            if ratio < 0.1:
                tip = " For very rare events (fraud, faults) also try gl.AnomalyDetector." if ratio < 0.02 else ""
                self._add("warning", "class_imbalance",
                          f"'{t}' is imbalanced: the smallest class is {ratio:.1%} the size of the largest. "
                          "Accuracy will look good even if the model ignores the small class.",
                          "Judge the model with F1 / balanced accuracy and use class_weight='balanced'." + tip,
                          [t], distribution=counts.head(20).to_dict())
        elif self._task == "regression":
            yn = pd.to_numeric(y, errors="coerce").dropna()
            if len(yn) > 20 and yn.min() > 0 and abs(float(yn.skew())) > 2:
                self._add("info", "skewed_target", f"'{t}' is strongly skewed (a few very large values).",
                          "Predicting log(target) usually works better for prices, incomes and counts.", [t])

    def _check_correlation(self):
        num = [c for c in self._features if pd.api.types.is_numeric_dtype(self._df[c])
               and not pd.api.types.is_bool_dtype(self._df[c]) and self._df[c].nunique() > 2]
        if len(num) < 2 or len(num) > 400:
            return
        corr = self._sample(self._df[num]).corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        pairs = [(a, b) for b in upper.columns for a in upper.index
                 if pd.notna(upper.loc[a, b]) and upper.loc[a, b] >= 0.98]
        if pairs:
            drop = list(dict.fromkeys(b for _, b in pairs))
            self._add("info", "redundant_feature",
                      f"{len(pairs)} pair(s) of columns are near-copies of each other (correlation ≥ 0.98), "
                      f"e.g. '{pairs[0][0]}' and '{pairs[0][1]}'.",
                      "Keep one of each pair; it makes explanations clearer.", drop, fixable=True,
                      pairs=pairs[:20])

    def _check_leakage(self):
        t = self._target
        if not t or not self._task:
            return
        df = self._df[self._df[t].notna()]
        if len(df) < 30:
            return
        y = df[t]
        if self._task == "classification":
            y = y.astype(str)
            if y.value_counts().min() < 2:
                keep = y.map(y.value_counts()) >= 2
                df, y = df[keep], y[keep]
        else:
            y = pd.to_numeric(y, errors="coerce")
            keep = y.notna()
            df, y = df[keep], y[keep]
        sample = self._sample(df)
        y_s = y.loc[sample.index]
        already = {c for i in self._issues if i.check in {"id_column", "constant_column"} for c in i.columns}
        cols = [c for c in self._features if c not in already][: self.max_leakage_columns]
        leaky, suspicious, scores = [], [], {}
        tl = str(t).lower()
        for c in cols:
            x = sample[c]
            if x.nunique(dropna=False) <= 1:
                continue
            # exact copy / one-to-one relabel of the target
            try:
                same = x.astype(str).reset_index(drop=True).equals(y_s.astype(str).reset_index(drop=True))
                one_to_one = (pd.crosstab(x.astype(str), y_s.astype(str)) > 0).sum(axis=1).max() == 1 \
                    and self._task == "classification" and x.nunique() <= y_s.nunique() * 2
            except Exception:
                same = one_to_one = False
            score = 1.0 if (same or one_to_one) else _single_feature_power(x, y_s, self._task,
                                                                             self.random_state)
            scores[c] = score
            if score >= max(self.leakage_threshold, 0.999) or same or one_to_one:
                leaky.append(c)
            elif score >= self.leakage_threshold:
                suspicious.append(c)
        metric = "balanced accuracy" if self._task == "classification" else "R²"
        if leaky:
            self._add("critical", "target_leakage",
                      f"Column(s) predict '{t}' almost perfectly on their own ({metric} ≈ "
                      f"{max(scores[c] for c in leaky):.3f}). They probably contain the answer (recorded after "
                      "the outcome, or derived from it), so the model will look great and fail in real use.",
                      "Drop them unless you will really know them at prediction time.", leaky, fixable=True,
                      scores={c: round(scores[c], 4) for c in leaky})
        if suspicious:
            self._add("warning", "possible_leakage",
                      f"Column(s) are suspiciously strong on their own ({metric} ≥ {self.leakage_threshold}).",
                      "Make sure their values are known before the outcome happens.", suspicious,
                      scores={c: round(scores[c], 4) for c in suspicious})
        named = [c for c in self._features if c not in leaky and len(tl) >= 3 and tl in str(c).lower()]
        if named:
            self._add("info", "target_in_name", f"Column names contain the target name '{t}'.",
                      "Check they are not computed from the target.", named)

    def _check_test(self, test: pd.DataFrame):
        train = self._df
        feats = self._features
        missing = [c for c in feats if c not in test.columns]
        if missing:
            self._add("critical", "test_missing_columns", f"The test data lacks {len(missing)} training column(s).",
                      "Give both sets the same columns (and names).", missing)
        extra = [c for c in test.columns if c not in train.columns]
        if extra:
            self._add("info", "test_extra_columns", f"The test data has {len(extra)} column(s) not in training.",
                      "They will be ignored.", extra)
        common = [c for c in feats if c in test.columns]
        if not common:
            return
        try:
            a = train[common].astype(str).agg("|".join, axis=1)
            b = test[common].astype(str).agg("|".join, axis=1)
            overlap = int(b.isin(set(a)).sum())
        except Exception:
            overlap = 0
        if overlap:
            pct = overlap / max(len(test), 1)
            self._add("critical" if pct >= 0.05 else "warning", "train_test_overlap",
                      f"{overlap:,} test rows ({pct:.1%}) also appear in the training data, so test scores "
                      "are too optimistic.", "Remove them from the test set.", count=overlap)
        from scipy.stats import ks_2samp

        drift, unseen = {}, {}
        for c in common:
            s, u = train[c].dropna(), test[c].dropna()
            if not len(s) or not len(u):
                continue
            if pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(u) and s.nunique() > 10:
                res = ks_2samp(s.sample(min(len(s), 5000), random_state=1),
                               u.sample(min(len(u), 5000), random_state=1))
                if res.pvalue < 0.001 and res.statistic > 0.1:
                    drift[c] = round(float(res.statistic), 3)
            elif _is_text(s):
                new = ~u.astype(str).isin(set(s.astype(str)))
                if new.mean() > 0.01:
                    unseen[c] = round(float(new.mean()), 3)
        if drift:
            worst = max(drift, key=drift.get)
            self._add("warning", "distribution_shift",
                      f"{len(drift)} column(s) are distributed differently in the test data "
                      f"(largest shift: '{worst}', KS={drift[worst]}).",
                      "The model may be less accurate on this data; check how each set was collected.",
                      sorted(drift, key=drift.get, reverse=True), ks=drift)
        if unseen:
            self._add("warning", "unseen_categories",
                      f"{len(unseen)} column(s) have categories in the test data never seen in training.",
                      "Collect training examples for them, or group rare values into 'other'.",
                      list(unseen), share=unseen)


def find_leaks(X: pd.DataFrame, y: Any, task: str, seed: int = 42) -> list[str]:
    """Columns of ``X`` that give away ``y`` on their own (used by ``gl.auto``)."""
    doctor = DataDoctor(sample_size=5_000, random_state=seed)
    target = "__target__"
    frame = X.reset_index(drop=True)
    frame.columns = [str(c) for c in frame.columns]
    frame = frame.assign(**{target: np.asarray(y)})
    doctor._issues, doctor._df, doctor._target, doctor._task = [], frame, target, task
    doctor._features = [c for c in frame.columns if c != target]
    try:
        doctor._check_leakage()
    except Exception:  # advice must never stop training
        return []
    by_name = {str(c): c for c in X.columns}
    return [by_name[c] for i in doctor._issues if i.check == "target_leakage" for c in i.columns]


def check(data: Any, target: str | None = None, *, test: Any = None, task: str | None = None,
          verbose: bool = False, **options: Any) -> DataCheckup:
    """Check a dataset for the problems that most often break models.

    Args:
        data: DataFrame, file path, URL or anything ``gurulearn.read`` accepts.
        target: the column you want to predict (enables label and leakage checks).
        test: optional test/new data to compare with ``data`` (drift, overlap,
            missing columns, unseen categories).
        task: "classification" or "regression" (inferred when omitted).
        verbose: print the result.
        **options: passed to :class:`DataDoctor` (``sample_size``,
            ``leakage_threshold`` ...).

    Returns:
        :class:`DataCheckup`: print it, ``.fix()`` it, ``.report()`` it.
    """
    return DataDoctor(**options).check(data, target, test=test, task=task, verbose=verbose)
