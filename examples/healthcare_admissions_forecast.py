"""Healthcare: forecast daily admissions per ward for the next two weeks."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("hospital_admissions")

fc = gl.Forecaster(horizon=14).fit(df, target="admissions", date="date", id_column="ward")
print(fc.evaluate())                         # back-test error on the last 14 days
print(fc.predict().head(14))                 # forecast with 80% / 95% ranges
fc.plot(series="emergency", show=False, save_path="emergency_forecast.png")
