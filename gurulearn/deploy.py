"""
Turn a trained model into a web app in one line.

    >>> model.serve()                          # Gradio UI in the browser
    >>> model.serve("fastapi", port=8000)      # JSON API
    >>> model.export_app("my_app/")            # folder you can deploy anywhere
    >>> gurulearn.serve(agent)                 # chat UI for a QAAgent

Gradio needs ``pip install gradio``; the API needs
``pip install fastapi uvicorn python-multipart``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _kind(model: Any) -> str:
    kind = getattr(model, "gurulearn_type", "")
    if kind:
        return kind
    if type(model).__name__ == "QAAgent":
        return "qa"
    if type(model).__name__ == "OCRPredictor":
        return "ocr"
    raise TypeError(f"Don't know how to serve a {type(model).__name__}")


def _jsonable(x: Any) -> Any:
    if isinstance(x, pd.DataFrame):
        return json.loads(x.to_json(orient="records", date_format="iso"))
    if isinstance(x, (np.ndarray, pd.Series)):
        return [_jsonable(v) for v in list(x)]
    if isinstance(x, (np.generic,)):
        return x.item()
    if hasattr(x, "__dataclass_fields__"):
        return {k: _jsonable(getattr(x, k)) for k in x.__dataclass_fields__}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def predict_json(model: Any, payload: Any) -> Any:
    """Run a prediction from a JSON payload and return JSON-friendly output.

    * tables / anomaly: a dict (one row) or a list of dicts, or
      ``{"rows": [...]}``
    * text: a string, a list of strings, or ``{"texts": [...]}``
    * forecast: ``{"horizon": 14, "series": "store_1"}``
    * QAAgent: ``{"question": "..."}``
    """
    kind = _kind(model)
    if kind == "qa":
        q = payload.get("question") if isinstance(payload, dict) else str(payload)
        return {"answer": _jsonable(model.ask(q, return_sources=True))}
    if kind == "forecast":
        p = payload if isinstance(payload, dict) else {}
        return {"forecast": _jsonable(model.predict(horizon=p.get("horizon"), series=p.get("series")))}
    if kind == "text":
        texts = payload.get("texts", payload.get("text")) if isinstance(payload, dict) else payload
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        labels = model.predict(texts)
        out: dict[str, Any] = {"predictions": _jsonable(labels)}
        try:
            out["probabilities"] = _jsonable(model.predict_proba(texts))
        except Exception:
            pass
        return out
    rows = payload.get("rows", payload) if isinstance(payload, dict) and "rows" in payload else payload
    df = pd.DataFrame([rows]) if isinstance(rows, dict) else pd.DataFrame(list(rows))
    if kind == "anomaly":
        res = model.predict(df)
        return {"anomaly_score": _jsonable(res["anomaly_score"]),
                "is_anomaly": _jsonable(res["is_anomaly"])}
    out = {"predictions": _jsonable(model.predict(df))}
    try:
        out["probabilities"] = _jsonable(model.predict_proba(df))
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Gradio
# ---------------------------------------------------------------------------

def build_gradio(model: Any, title: str | None = None):
    """Build (but do not launch) a Gradio app for the model."""
    try:
        import gradio as gr
    except ImportError as e:
        raise ImportError("The web UI needs Gradio: pip install gradio") from e

    kind = _kind(model)
    title = title or {
        "tabular": f"Predict {getattr(model, 'target_name', '')}",
        "text": "Text classifier", "forecast": f"Forecast {getattr(model, 'target_name', '')}",
        "anomaly": "Anomaly checker", "image": "Image classifier", "audio": "Audio classifier",
        "qa": "Ask your documents", "ocr": "Read text from an image",
    }.get(kind, "gurulearn model")

    if kind == "qa":
        def chat(message, history):
            return str(model.ask(message))
        return gr.ChatInterface(chat, title=title)

    if kind == "ocr":
        def read_text(img):
            return model.predict(np.asarray(img.convert("L"))).text
        return gr.Interface(read_text, gr.Image(type="pil"), gr.Textbox(label="Text"), title=title)

    if kind == "image":
        def classify(img):
            res = model.predict(image=img, top_k=min(5, len(model.classes)))
            return {k: float(v) for k, v in res.top_k}
        return gr.Interface(classify, gr.Image(type="pil"), gr.Label(), title=title)

    if kind == "audio":
        def classify_audio(path):
            res = model.predict(path)
            labels = model.summary()["classes"]
            return {labels[i]: float(p) for i, p in enumerate(res.all_probabilities)} \
                if labels else {res.label: res.confidence}
        return gr.Interface(classify_audio, gr.Audio(type="filepath"), gr.Label(), title=title)

    if kind == "text":
        def classify_text(text):
            proba = model.predict_proba([text]).iloc[0]
            return {str(k): float(v) for k, v in proba.items()}
        return gr.Interface(classify_text, gr.Textbox(lines=4, label=model.text_column),
                            gr.Label(), title=title)

    if kind == "forecast":
        inputs = [gr.Number(value=model.horizon, precision=0, label="Steps ahead")]
        if model.id_column:
            inputs.append(gr.Dropdown([str(i) for i in model._ids], value=str(model._ids[0]),
                                      label=model.id_column))

        def forecast(h, series=None):
            sid = None
            if series is not None:
                sid = next((i for i in model._ids if str(i) == str(series)), None)
            fig = model.plot(horizon=int(h or model.horizon), series=sid, show=False)
            return fig, model.predict(horizon=int(h or model.horizon), series=sid).round(3)
        return gr.Interface(forecast, inputs, [gr.Plot(), gr.Dataframe()], title=title)

    # tables and anomaly detection
    schema = model.input_schema()
    components = []
    for col in schema:
        label, t = col["name"], col["type"]
        if t == "number":
            components.append(gr.Number(value=col.get("default"), label=label))
        elif t == "category":
            ch = col.get("choices") or []
            components.append(gr.Dropdown(ch, value=ch[0] if ch else None, label=label,
                                          allow_custom_value=True))
        elif t == "bool":
            components.append(gr.Checkbox(label=label))
        elif t == "date":
            components.append(gr.Textbox(label=label, placeholder="YYYY-MM-DD"))
        else:
            components.append(gr.Textbox(label=label, lines=2 if t == "text" else 1))
    names = [c["name"] for c in schema]

    def run(*values):
        row = {n: v for n, v in zip(names, values)}
        if kind == "anomaly":
            score = float(model.score(row)[0])
            return {"unusual" if score > 0 else "normal": 1.0}, f"anomaly score: {score:.3f}"
        pred = model.predict(row)[0]
        try:
            proba = model.predict_proba(row).iloc[0]
            return {str(k): float(v) for k, v in proba.items()}, f"prediction: {pred}"
        except Exception:
            return {str(pred): 1.0}, f"prediction: {pred}"

    return gr.Interface(run, components, [gr.Label(), gr.Textbox(label="Result")], title=title)


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

def build_fastapi(model: Any, title: str | None = None):
    """Build a FastAPI app with ``GET /`` (model info) and ``POST /predict``."""
    try:
        from fastapi import FastAPI, File, Request, UploadFile
    except ImportError as e:
        raise ImportError("The API needs: pip install fastapi uvicorn python-multipart") from e
    # Annotations are strings here (``from __future__ import annotations``);
    # FastAPI resolves them through the module globals.
    globals().update(Request=Request, UploadFile=UploadFile, File=File)

    kind = _kind(model)
    app = FastAPI(title=title or f"gurulearn {kind} model")

    @app.get("/")
    def info() -> dict[str, Any]:
        summary = model.summary() if hasattr(model, "summary") else {"type": kind}
        schema = model.input_schema() if hasattr(model, "input_schema") else []
        return _jsonable({"model": summary, "inputs": schema})

    if kind in ("image", "audio", "ocr"):
        import tempfile

        @app.post("/predict")
        async def predict_file(file: UploadFile = File(...)) -> Any:
            suffix = Path(file.filename or "upload").suffix or (".png" if kind != "audio" else ".wav")
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(await file.read())
                path = tmp.name
            try:
                if kind == "image":
                    res = model.predict(path, top_k=min(5, len(model.classes)))
                else:
                    res = model.predict(path)
                return _jsonable(res)
            finally:
                Path(path).unlink(missing_ok=True)
    else:
        @app.post("/predict")
        async def predict(request: Request) -> Any:
            payload = await request.json()
            return predict_json(model, payload)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def serve(model: Any, kind: str = "gradio", host: str = "127.0.0.1", port: int | None = None,
          share: bool = False, **kwargs: Any) -> Any:
    """Start a local web app for a model (or a saved model path)."""
    if isinstance(model, (str, Path)):
        from .loader import load

        model = load(model)
    if kind == "gradio":
        demo = build_gradio(model)
        return demo.launch(server_name=host, server_port=port, share=share, **kwargs)
    if kind == "fastapi":
        try:
            import uvicorn
        except ImportError as e:
            raise ImportError("The API needs: pip install fastapi uvicorn") from e
        uvicorn.run(build_fastapi(model), host=host, port=port or 8000, **kwargs)
        return None
    raise ValueError("kind must be 'gradio' or 'fastapi'")


# ---------------------------------------------------------------------------
# Export a deployable folder
# ---------------------------------------------------------------------------

_MODEL_FILE = {"image": "model.pth", "audio": "model"}

_GRADIO_APP = '''"""Gradio app generated by gurulearn. Run:  python app.py"""
import gurulearn as gl
from gurulearn.deploy import build_gradio

model = gl.load("{model_file}")
demo = build_gradio(model)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
'''

_FASTAPI_APP = '''"""JSON API generated by gurulearn. Run:  uvicorn app:app --host 0.0.0.0 --port 8000

GET  /          model info and expected inputs
POST /predict   {example}
"""
import gurulearn as gl
from gurulearn.deploy import build_fastapi

model = gl.load("{model_file}")
app = build_fastapi(model)
'''

_DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE {port}
CMD {cmd}
"""


def export_app(model: Any, out_dir: str | Path = "gurulearn_app", kind: str = "gradio",
               model_path: str | Path | None = None) -> Path:
    """Write a ready-to-deploy app folder: app.py, the model, requirements.txt,
    a Dockerfile and a README. Works on Hugging Face Spaces (Gradio), Render,
    Railway, a VM, or anywhere Docker runs.
    """
    from . import __version__

    if kind not in ("gradio", "fastapi"):
        raise ValueError("kind must be 'gradio' or 'fastapi'")
    mkind = _kind(model)
    if mkind == "qa":
        raise ValueError("QAAgent apps can't be exported (they need your LLM setup); use serve()")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_file = _MODEL_FILE.get(mkind, "model.joblib")
    if model_path is not None:
        src = Path(model_path)
        if src.is_dir():
            shutil.copytree(src, out / model_file, dirs_exist_ok=True)
        else:
            model_file = "model" + src.suffix
            shutil.copy2(src, out / model_file)
            if src.with_suffix(".json").exists():
                shutil.copy2(src.with_suffix(".json"), out / Path(model_file).with_suffix(".json"))
    else:
        verbose = getattr(model, "verbose", None)
        if verbose is not None:
            model.verbose = False
        model.save(out / model_file)
        if verbose is not None:
            model.verbose = verbose

    extras = {"image": "vision", "audio": "audio"}.get(mkind)
    pkg = f"gurulearn[{extras}]>={__version__}" if extras else f"gurulearn>={__version__}"
    reqs = [pkg] + (["gradio>=4"] if kind == "gradio" else
                    ["fastapi>=0.100", "uvicorn>=0.23", "python-multipart>=0.0.6"])
    (out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")

    example = {
        "tabular": '{"rows": [{"column": "value", ...}]}',
        "anomaly": '{"rows": [{"column": "value", ...}]}',
        "text": '{"texts": ["some text"]}',
        "forecast": '{"horizon": 14}',
    }.get(mkind, "multipart file upload (field name: file)")
    if kind == "gradio":
        (out / "app.py").write_text(_GRADIO_APP.format(model_file=model_file), encoding="utf-8")
        port, cmd, run = 7860, '["python", "app.py"]', "python app.py"
    else:
        (out / "app.py").write_text(_FASTAPI_APP.format(model_file=model_file, example=example),
                                    encoding="utf-8")
        port, cmd = 8000, '["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]'
        run = "uvicorn app:app --port 8000"
    (out / "Dockerfile").write_text(_DOCKERFILE.format(port=port, cmd=cmd), encoding="utf-8")
    (out / "README.md").write_text(
        f"# gurulearn {mkind} app\n\n"
        f"```bash\npip install -r requirements.txt\n{run}\n```\n\n"
        f"Or with Docker:\n\n```bash\ndocker build -t my-model .\n"
        f"docker run -p {port}:{port} my-model\n```\n"
        + ("\nOn Hugging Face Spaces, create a Gradio Space and upload this folder.\n"
           if kind == "gradio" else f"\nPOST /predict with: `{example}`\n"),
        encoding="utf-8")
    return out
