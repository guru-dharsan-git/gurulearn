"""Any field: train an image classifier from a folder of labelled images.

data/
  healthy/  img1.jpg ...
  diseased/ img2.jpg ...

Works for plant disease, X-rays, product defects, wildlife, documents ...
"""
import sys

import gurulearn as gl

folder = sys.argv[1] if len(sys.argv) > 1 else "data/"

clf = gl.ImageClassifier().fit(
    folder,
    model_name="mobilenet",        # or "resnet18", "efficientnet_v2_s", "timm:convnext_nano"
    epochs=10,
    class_weight="balanced",
    patience=3,                    # stop early when it stops improving
)
print(clf.evaluate())
clf.save("image_model.pth")
clf.export_app("image_app")        # drag-and-drop web app
