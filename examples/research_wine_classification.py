"""Research: compare many models on a real dataset with proper cross-validation."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("wine")

model = gl.MLModelAnalysis(cv=10)
print(model.compare_models(df, target_column="cultivar"))   # every model, 10-fold CV
model.fit(df, target="cultivar")
print(model.explain(method="permutation").head(8))
