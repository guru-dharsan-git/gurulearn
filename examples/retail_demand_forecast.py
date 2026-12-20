"""Retail: forecast units sold per store for the next 30 days."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("retail_sales")

fc = gl.Forecaster(horizon=30).fit(df, target="units_sold", date="date", id_column="store")
plan = fc.predict()
print(plan.groupby("store")["forecast"].sum().round())   # stock to order per store
fc.report("demand_forecast.html")
