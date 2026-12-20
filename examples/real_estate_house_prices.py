"""Real estate: estimate a home's price, then share it as a web app."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("house_prices")

model = gl.MLModelAnalysis(metric="mae").fit(df, target="price")
print(model.predict({"area_sqft": 1800, "bedrooms": 3, "location": "suburb",
                     "age_years": 10, "parking": "yes"}))

model.export_app("house_price_app")          # app.py + Dockerfile, ready for HF Spaces
# model.serve()                               # or open it in your browser right now
