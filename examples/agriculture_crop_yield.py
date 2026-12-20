"""Agriculture: predict crop yield from rainfall, temperature, soil and fertiliser."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("crop_yield")

model = gl.MLModelAnalysis().fit(df, target="yield_tonnes_per_ha")
print(model.predict({"crop": "rice", "rainfall_mm": 1100, "avg_temp_c": 27,
                     "fertilizer_kg_ha": 180, "soil": "loam", "irrigated": "yes"}))
print(model.explain())
