"""Business: which customers are about to cancel?"""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("customer_churn")

model = gl.MLModelAnalysis(metric="roc_auc", class_weight="balanced").fit(df, target="churned")
at_risk = df.drop(columns="churned").head(200)
at_risk["churn_probability"] = model.predict_proba(at_risk)["yes"].round(3)
print(at_risk.sort_values("churn_probability", ascending=False).head(10))
