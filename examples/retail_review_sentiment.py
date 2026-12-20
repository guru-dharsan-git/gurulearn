"""Retail: classify product reviews as positive or negative."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("product_reviews")

clf = gl.TextClassifier().fit(df, target="sentiment", text="review")
print(clf.predict(["Love it, great value", "Broke after two days"]))
print(clf.predict_proba(["It's okay I guess"]).round(2))
