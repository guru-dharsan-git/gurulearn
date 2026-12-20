# Image enhancement — `ImageEnhancer`

Presets: `ct`, `xray`, `mri`, `ultrasound`, `microscopy`, `document`, `photo`, `low_light`, `satellite`.

```python
enh = gl.ImageEnhancer("document")
clean = enh.enhance("scan.jpg")
enh.process_batch("scans/", "clean/", compare=True)
gl.ImageEnhancer(steps=["grayscale", ("nlm", {"strength": 5}), "binarize", my_function])
```
Steps: `grayscale`, `median`, `bilateral`, `nlm`, `clahe`, `sharpen`, `unsharp`, `gamma`, `binarize`, `deskew`, `normalize`.
