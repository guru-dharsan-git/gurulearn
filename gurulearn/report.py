"""
Self-contained HTML reports for any gurulearn model.

    >>> model.report("report.html")        # or gurulearn.make_report(model, ...)

The file has no external dependencies (charts are inline SVG / PNG), so it
can be e-mailed, attached to a ticket or opened offline.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
from pathlib import Path
from typing import Any

_CSS = """
:root{--fg:#1d2433;--muted:#5b6475;--line:#e3e6ec;--bg:#ffffff;--panel:#f6f7f9;--accent:#3b6fd8}
@media (prefers-color-scheme: dark){:root{--fg:#e7e9ee;--muted:#a3aab8;--line:#2d3340;--bg:#14171d;--panel:#1b1f27;--accent:#7aa2f7}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:40px 24px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 24px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:22px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600;font-size:13px}
pre,code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto}
.best td{font-weight:600}.note{color:var(--muted);font-size:13px}
svg text{fill:var(--fg);font-size:12px}svg .bar{fill:var(--accent)}img{max-width:100%;border-radius:8px}
footer{margin-top:48px;color:var(--muted);font-size:12px}
"""


def _e(x: Any) -> str:
    return html.escape(str(x))


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v != v:  # NaN
            return "–"
        return f"{v:,.4f}" if abs(v) < 1000 else f"{v:,.1f}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_e(i) for i in v[:30]) + (" …" if len(v) > 30 else "")
    return _e(v)


def _bars(items: list[tuple[str, float]], width: int = 900, value_fmt: str = "{:.3f}") -> str:
    """Horizontal bar chart as inline SVG."""
    items = [(str(k), float(v)) for k, v in items if v == v]
    if not items:
        return ""
    row, label_w = 24, min(320, max(len(k) for k, _ in items) * 7 + 16)
    vmax = max(abs(v) for _, v in items) or 1.0
    plot_w = width - label_w - 80
    h = row * len(items) + 8
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img">']
    for i, (k, v) in enumerate(items):
        y = i * row + 4
        w = max(1.0, abs(v) / vmax * plot_w)
        label = k if len(k) <= 44 else k[:42] + "…"
        parts.append(f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end">{_e(label)}</text>')
        parts.append(f'<rect class="bar" x="{label_w}" y="{y + 3}" width="{w:.1f}" height="{row - 8}" rx="3"/>')
        parts.append(f'<text x="{label_w + w + 6:.1f}" y="{y + 15}">{_e(value_fmt.format(v))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return f'<img alt="chart" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _cards(d: dict[str, Any]) -> str:
    cells = [f'<div class="card"><div class="k">{_e(k.replace("_", " "))}</div>'
             f'<div class="v">{_fmt(v)}</div></div>'
             for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return f'<div class="cards">{"".join(cells)}</div>' if cells else ""


def _table(rows: list[dict[str, Any]], best: int | None = None) -> str:
    if not rows:
        return ""
    cols = list(rows[0])
    head = "".join(f"<th>{_e(c)}</th>" for c in cols)
    body = "".join(
        f'<tr{" class=best" if i == best else ""}>' + "".join(f"<td>{_fmt(r.get(c))}</td>" for c in cols) + "</tr>"
        for i, r in enumerate(rows))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _scores_section(summary: dict[str, Any], lower_is_better: bool = False) -> str:
    scores = {k: v for k, v in (summary.get("model_scores") or {}).items()
              if isinstance(v, (int, float)) and v == v and abs(v) != float("inf")}
    if not scores:
        return ""
    order = sorted(scores.items(), key=lambda kv: kv[1], reverse=not lower_is_better)
    rows = [{"model": k, "score": v} for k, v in order]
    chosen = summary.get("model")
    best = next((i for i, r in enumerate(rows) if r["model"] == chosen), 0)
    what = "lower is better" if lower_is_better else "higher is better"
    return (f"<h2>Models compared</h2><p class=note>Cross-validated / back-tested score, {what}. "
            f"The highlighted model was selected.</p>" + _table(rows, best))


def _sections(model: Any) -> list[str]:
    out: list[str] = []
    s = model.summary() if hasattr(model, "summary") else {}
    kind = s.get("type")
    metrics = {k: v for k, v in (s.get("metrics") or {}).items() if k != "report"}

    if kind == "tabular":
        out.append("<h2>Results on held-out data</h2>" + _cards(metrics))
        report = (s.get("metrics") or {}).get("classification_report")
        if report:
            out.append(f"<pre>{_e(report)}</pre>")
        out.append(_scores_section(s))
        try:
            imp = model.explain(top_n=15)
            method = imp.attrs.get("method", "permutation")
            out.append(f"<h2>What drives the predictions</h2><p class=note>Importance of each input "
                       f"column ({_e(method)}).</p>"
                       + _bars(list(zip(imp["feature"], imp["importance"]))))
        except Exception as e:  # pragma: no cover - explanation is optional
            out.append(f"<p class=note>Feature importance unavailable: {_e(e)}</p>")
        schema = model.input_schema()
        if schema:
            out.append("<h2>Inputs</h2>" + _table([
                {"column": c["name"], "type": c["type"],
                 "values": (", ".join(c.get("choices", [])[:8]) if c.get("choices")
                            else (f'{c["min"]:g} … {c["max"]:g}' if "min" in c else ""))}
                for c in schema]))
    elif kind == "text":
        out.append("<h2>Results on held-out data</h2>" + _cards(metrics))
        report = getattr(model, "metrics", {}).get("report")
        if report:
            out.append(f"<pre>{_e(report)}</pre>")
        out.append(_scores_section(s))
        try:
            words = model.top_words(10)
            for label, g in words.groupby("label"):
                out.append(f"<h2>Words that signal “{_e(label)}”</h2>"
                           + _bars(list(zip(g["word"], g["weight"]))))
        except Exception:
            pass
    elif kind == "forecast":
        out.append("<h2>Back-test on the most recent data</h2>" + _cards(metrics))
        out.append(_scores_section(s, lower_is_better=True))
        try:
            ids = getattr(model, "_ids", [None])[:3]
            for sid in ids:
                fig = model.plot(series=sid, show=False)
                out.append(f"<h2>Forecast{(' — ' + _e(sid)) if sid is not None else ''}</h2>{_png(fig)}")
            out.append("<h2>Forecast table</h2>" + _table(
                model.predict().head(60).to_dict(orient="records")))
        except Exception as e:  # pragma: no cover
            out.append(f"<p class=note>Forecast plot unavailable: {_e(e)}</p>")
    elif kind == "anomaly":
        out.append("<h2>Results</h2>" + (_cards(metrics) or
                                          "<p class=note>No labels were given, so precision and recall "
                                          "are not available.</p>"))
        schema = model.input_schema()
        out.append("<h2>Columns used</h2>" + _table([{"column": c["name"], "type": c["type"]}
                                                     for c in schema]))
    elif kind == "image":
        hist = getattr(model, "history", None)
        if hist is not None and hist.train_acc:
            import matplotlib

            matplotlib.use("Agg", force=False)
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
            ax[0].plot(hist.train_acc, label="train")
            ax[0].plot(hist.val_acc, label="validation")
            ax[0].set_title("Accuracy")
            ax[0].legend()
            ax[1].plot(hist.train_loss, label="train")
            ax[1].plot(hist.val_loss, label="validation")
            ax[1].set_title("Loss")
            ax[1].legend()
            out.append("<h2>Training</h2>" + _cards({"best_val_acc": hist.best_val_acc}) + _png(fig))
        try:
            ev = model.evaluate()
            out.append("<h2>Validation results</h2>" + _cards(ev) + f"<pre>{_e(ev['report'])}</pre>")
        except Exception:
            pass
    else:
        if metrics:
            out.append("<h2>Metrics</h2>" + _cards(metrics))
    return [o for o in out if o]


def _usage(model: Any, kind: str | None) -> str:
    ext = {"image": "model.pth", "audio": "model_dir"}.get(kind or "", "model.joblib")
    example = {
        "tabular": "model.predict({...one row as a dict...})",
        "text": 'model.predict(["some text"])',
        "forecast": "model.predict(horizon=14)",
        "anomaly": "model.predict(new_rows_df)",
        "image": 'model.predict("photo.jpg", top_k=3)',
        "audio": 'model.predict("clip.wav")',
    }.get(kind or "", "model.predict(...)")
    return ("<h2>Use this model</h2><pre>import gurulearn as gl\n"
            f'model = gl.load("{ext}")\n{_e(example)}\n\n'
            f'# share it as a web app\nmodel.serve()             # or: model.export_app("app/")</pre>')


def make_report(model: Any, path: str | Path = "report.html", title: str | None = None) -> Path:
    """Write an HTML report for a trained gurulearn model and return its path."""
    from . import __version__

    s = model.summary() if hasattr(model, "summary") else {}
    kind = s.get("type")
    nice = {"tabular": "Table model", "text": "Text classifier", "forecast": "Forecast",
            "anomaly": "Anomaly detector", "image": "Image classifier",
            "audio": "Audio classifier"}.get(kind or "", type(model).__name__)
    title = title or f"{nice}" + (f": {s['target']}" if s.get("target") else "")
    facts = []
    for key in ("task", "model", "metric", "freq", "horizon", "series", "method", "input_size"):
        if s.get(key) not in (None, "", []):
            facts.append(f"{key.replace('_', ' ')}: <b>{_fmt(s[key])}</b>")
    if s.get("classes"):
        facts.append(f"classes: <b>{_fmt(s['classes'])}</b>")
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = "".join(_sections(model))
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{_e(title)}</h1>
<p class="sub">{' · '.join(facts)}</p>
{body}
{_usage(model, kind)}
<footer>Generated {now} with gurulearn {__version__}</footer>
</main></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path
