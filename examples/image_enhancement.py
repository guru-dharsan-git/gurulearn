"""Any field: clean up images before you look at them or feed them to a model."""
import sys

from gurulearn import ImageEnhancer

print(ImageEnhancer.presets())     # ct, xray, mri, ultrasound, microscopy, document, photo, low_light, satellite

src = sys.argv[1] if len(sys.argv) > 1 else "scans/"
ImageEnhancer("document").process_batch(src, "enhanced/", compare=True)

# Your own pipeline:
custom = ImageEnhancer(steps=["grayscale", ("nlm", {"strength": 5}), ("clahe", {"clip_limit": 3})])
