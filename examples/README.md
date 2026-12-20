# gurulearn examples by field

Every example runs offline in seconds with the built-in sample data
(`gurulearn.datasets`). Swap in your own CSV / Excel / database with
`gl.read(...)` and the same code works.

| Field | Example | What it shows |
|---|---|---|
| Healthcare | [healthcare_heart_disease.py](healthcare_heart_disease.py) | Classification tuned for recall, explanations, HTML report |
| Healthcare | [healthcare_triage_notes.py](healthcare_triage_notes.py) | Text classification of clinical notes |
| Healthcare | [healthcare_admissions_forecast.py](healthcare_admissions_forecast.py) | Forecasting many series (wards) at once |
| Finance | [finance_loan_default.py](finance_loan_default.py) | Imbalanced classification, probabilities |
| Finance | [finance_fraud_detection.py](finance_fraud_detection.py) | Anomaly detection without labels |
| Real estate | [real_estate_house_prices.py](real_estate_house_prices.py) | Regression + exporting a web app |
| Education | [education_student_performance.py](education_student_performance.py) | `gl.auto()` and what drives results |
| Retail | [retail_demand_forecast.py](retail_demand_forecast.py) | Demand forecasting per store |
| Retail | [retail_review_sentiment.py](retail_review_sentiment.py) | Sentiment analysis |
| Business | [business_customer_churn.py](business_customer_churn.py) | Churn risk scores |
| Customer service | [customer_service_ticket_routing.py](customer_service_ticket_routing.py) | Ticket routing, save / load |
| Agriculture | [agriculture_crop_yield.py](agriculture_crop_yield.py) | Crop yield regression |
| Manufacturing | [manufacturing_predictive_maintenance.py](manufacturing_predictive_maintenance.py) | Failure detection from sensors |
| Energy | [energy_load_forecast.py](energy_load_forecast.py) | Hourly load forecasting |
| Research | [research_wine_classification.py](research_wine_classification.py) | Model comparison with 10-fold CV |
| Any | [documents_question_answering.py](documents_question_answering.py) | Chat with PDFs / Word files (local or hosted LLM) |
| Any | [images_any_domain.py](images_any_domain.py) | Image classification from folders |
| Any | [image_enhancement.py](image_enhancement.py) | Image clean-up presets |
| Business / finance | [document_extraction.py](document_extraction.py) | Invoices, receipts, bank statements, resumes (scans) -> Excel |

Notebooks for Google Colab are in [`notebooks/`](../notebooks).
