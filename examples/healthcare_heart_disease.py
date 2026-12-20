"""Healthcare: predict heart disease from patient vitals.

Recall matters more than accuracy here (missing a sick patient is worse
than a false alarm), so we tell gurulearn to pick the model by recall and
to give the rarer class more weight.
"""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("heart_disease")

model = gl.MLModelAnalysis(metric="recall", class_weight="balanced")
model.fit(df, target="heart_disease")

print(model.evaluate())                      # accuracy, recall, precision, F1 ...
print(model.explain().head())                # which measurements matter most
print(model.predict({"age": 63, "sex": "male", "resting_bp": 150, "cholesterol": 280,
                     "smoker": "yes", "diabetic": "no", "max_heart_rate": 120,
                     "chest_pain": "typical"}))

model.report("heart_disease_report.html")    # share with your team
model.save("heart_disease.joblib")
