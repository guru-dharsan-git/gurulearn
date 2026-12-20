# gurulearn

**Machine learning for every field, in a few lines.** Tables, text, time series, images, audio and documents, with one simple API, explanations, reports and a web app for every model.

```python
import gurulearn as gl

gl.check("patients.xlsx", target="readmitted")         # find leaks, ID columns, typos before training
model = gl.auto("patients.xlsx", target="readmitted")
model.evaluate()
model.explain()
model.report("report.html")
model.serve()
```

- **One API everywhere:** `fit`, `predict`, `evaluate`, `save`, `load`.
- **Made for non-experts:** sensible defaults, automatic model choice, plain-language reports.
- **Flexible for experts:** bring your own model, metric, preprocessing, backbone or LLM.
- **Private by default:** everything runs locally, including the document Q&A agent (Ollama).

Start with [Getting started](getting-started.md) or jump to the [recipes for your field](by-field.md).
