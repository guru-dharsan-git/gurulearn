"""Energy: forecast hourly electricity demand for the next two days."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("energy_load")

fc = gl.Forecaster(horizon=48).fit(df, target="load_mw", date="timestamp")
print(fc.evaluate())
print(fc.predict().head())
