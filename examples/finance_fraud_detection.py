"""Finance: flag suspicious card transactions without needing fraud labels."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("card_transactions", n=5000)
transactions = df.drop(columns="is_fraud")          # pretend we have no labels

detector = gl.AnomalyDetector(contamination=0.01).fit(transactions)
print(detector.top_anomalies(transactions, n=5))
print(detector.explain(transactions, n=5))          # why each row looks unusual

# If you do have some labels, check how well it does:
print(detector.evaluate(df, target="is_fraud"))
