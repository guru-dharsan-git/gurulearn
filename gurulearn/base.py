"""
Shared building blocks for every gurulearn model.

Every model in gurulearn speaks the same small language:

* ``fit(data, target=...)`` trains and returns the model itself,
* ``predict(...)`` makes predictions,
* ``evaluate(data, target=...)`` returns a dict of metrics,
* ``save(path)`` writes the model to disk,
* ``Model.load(path)`` (or ``gurulearn.load(path)``) reads it back.

Older method names (``train_and_evaluate``, ``train``, ``audiotrain``,
``load_model`` ...) keep working.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

# Key stored in every joblib file written by gurulearn so that
# ``gurulearn.load`` knows which class to rebuild.
TYPE_KEY = "gurulearn_type"
FORMAT_KEY = "gurulearn_format"


class hybridmethod:
    """A method that behaves differently on the class and on an instance.

    ``Model.load(path)`` (on the class) builds and returns a new model, while
    ``model.load(...)`` (on an instance) keeps the historical behaviour of
    that class. Used to add the unified ``load`` without breaking old code.
    """

    def __init__(self, fclass, finstance=None):
        self.fclass = fclass
        self.finstance = finstance
        functools.update_wrapper(self, fclass)

    def instancemethod(self, finstance):
        return type(self)(self.fclass, finstance)

    def __get__(self, obj, cls=None):
        if obj is None or self.finstance is None:
            return self.fclass.__get__(cls if cls is not None else type(obj), type(cls))
        return self.finstance.__get__(obj, cls)


class GuruModel:
    """Mixin with the parts of the unified API that every model shares."""

    #: Short name stored in saved files (set by subclasses).
    gurulearn_type: str = ""

    def fit(self, data: Any, target: str | None = None, **kwargs: Any) -> "GuruModel":
        raise NotImplementedError

    def evaluate(self, data: Any, target: str | None = None, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def save(self, path: str | Path) -> Path:
        raise NotImplementedError

    # -- describing the model to reports and generated apps ------------------
    def input_schema(self) -> list[dict[str, Any]]:
        """Describe the inputs ``predict`` expects.

        Each entry has ``name`` and ``type`` (one of ``number``, ``category``,
        ``text``, ``date``, ``image``, ``audio``, ``bool``) and, for
        categories, ``choices``. Used by ``gurulearn.deploy``.
        """
        return []

    def summary(self) -> dict[str, Any]:
        """A small JSON-friendly description of the trained model."""
        return {"type": self.gurulearn_type}

    def report(self, path: str | Path = "report.html", title: str | None = None) -> Path:
        """Write a self-contained HTML report about this model."""
        from .report import make_report

        return make_report(self, path, title=title)

    def export_app(self, out_dir: str | Path = "gurulearn_app", kind: str = "gradio",
                   model_path: str | Path | None = None) -> Path:
        """Write a ready-to-run Gradio or FastAPI app for this model."""
        from .deploy import export_app

        return export_app(self, out_dir, kind=kind, model_path=model_path)

    def serve(self, kind: str = "gradio", **kwargs: Any) -> Any:
        """Start a local web app (Gradio UI or FastAPI) for this model."""
        from .deploy import serve

        return serve(self, kind=kind, **kwargs)

    def __repr__(self) -> str:
        fitted = "fitted" if getattr(self, "is_fitted", False) else "not fitted"
        return f"<{type(self).__name__} ({fitted})>"
