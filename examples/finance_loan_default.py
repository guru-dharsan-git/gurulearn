"""Finance: who is likely to default on a loan? (imbalanced data)"""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("loan_default")

# Only ~12% of loans default: use F1 to pick the model and balance the classes
model = gl.MLModelAnalysis(metric="f1", class_weight="balanced",
                           models=["logistic_regression", "random_forest", "gradient_boosting"])
model.fit(df, target="defaulted")

applicant = {"annual_income": 42000, "loan_amount": 30000, "credit_score": 590,
             "years_employed": 1.0, "purpose": "business", "term_months": 60, "late_payments": 3}
print(model.predict(applicant), model.predict_proba(applicant).round(3).to_dict("records"))
print(model.explain().head())
