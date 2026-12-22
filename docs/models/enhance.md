# Image enhancement — `ImageEnhancer`

Presets: `ct`, `xray`, `mri`, `ultrasound`, `microscopy`, `document`, `photo`, `low_light`, `satellite`.

```python
enh = gl.ImageEnhancer("document")
clean = enh.enhance("scan.jpg")
enh.process_batch("scans/", "clean/", compare=True)
gl.ImageEnhancer(steps=["grayscale", ("nlm", {"strength": 5}), "binarize", my_function])
```
Steps: `grayscale`, `median`, `bilateral`, `nlm`, `clahe`, `sharpen`, `unsharp`, `gamma`, `binarize`, `deskew`, `normalize`.

## CT scans: `CTScanProcessor`

Medical image enhancement with quality metrics.

### Processing

```python
from gurulearn import CTScanProcessor

processor = CTScanProcessor(
    kernel_size=5,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
)

# Single image - supports .jpg, .png, .dcm, .nii
result = processor.process_ct_scan(
    "scan.jpg",
    output_folder="output/",
    compare=True               # Save side-by-side comparison
)

# Batch processing
results = processor.process_batch(
    input_folder="scans/",
    output_folder="processed/"
)
```

### Quality Metrics

```python
# result.metrics contains:
print(result.metrics.mse)      # Mean Squared Error
print(result.metrics.psnr)     # Peak Signal-to-Noise Ratio (dB)
print(result.metrics.snr)      # Signal-to-Noise Ratio (dB)
print(result.metrics.detail_preservation)  # Percentage
```

### Individual Operations

```python
import numpy as np

# Apply individual filters
sharpened = processor.sharpen(image)
denoised = processor.median_denoise(image)
enhanced = processor.enhance_contrast(image)
bilateral = processor.bilateral_denoise(image)

# Compare quality
metrics = processor.evaluate_quality(original, processed)
```
