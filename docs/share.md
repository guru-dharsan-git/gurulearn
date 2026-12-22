# Explain, report and share

## Explain
```python
model.explain()                # importance of each input column (SHAP if installed, else permutation)
model.explain_prediction(row)  # contribution of each column to one prediction (needs shap)
text_model.top_words()         # words that signal each label
detector.explain(df)           # which columns make each flagged row unusual
```

## Report
`model.report("report.html")` writes one self-contained HTML file with metrics, the models that were compared, the main drivers, inputs and a usage snippet. It works offline and can be attached to an e-mail.

## Web app and API
```python
model.serve()                        # Gradio UI   (pip install "gurulearn[app]")
model.serve("fastapi", port=8000)    # JSON API: GET / (info), POST /predict
model.export_app("my_app/")          # folder with app.py, model, requirements.txt, Dockerfile
```

`POST /predict` payloads: tables `{"rows": [{...}]}`, text `{"texts": ["..."]}`, forecasts `{"horizon": 14}`, images and audio as a file upload (`file`).
