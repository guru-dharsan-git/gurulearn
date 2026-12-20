"""Manufacturing: catch sensor readings that signal a machine failure."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("machine_sensors", n=3000)

detector = gl.AnomalyDetector(contamination=0.02, drop_columns=["machine"])
detector.fit(df, target="failure")            # labels used only to report precision / recall
print(detector.metrics)
print(detector.top_anomalies(df.drop(columns="failure"), n=5))
