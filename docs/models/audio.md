# Audio — `AudioRecognition`

```python
model = gl.AudioRecognition().fit("sounds/", epochs=50, model_dir="audio_model")
model.predict("clip.wav"); model.predict(["a.wav", "b.wav"])
model.evaluate("sounds_test/")
model = gl.AudioRecognition.load("audio_model")
```
Use cases: machine noise diagnostics, bird / animal calls, cough classification, spoken keywords.
