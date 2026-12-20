# Images — `ImageClassifier`

```python
clf = gl.ImageClassifier().fit("data/train", model_name="mobilenet", epochs=10)
clf = gl.ImageClassifier().fit(df, target="label", image_column="path")
```

`model_name`: built-in (`simple_cnn`, `vgg16`, `resnet50`, `mobilenet`, `inceptionv3`, `densenet`, `efficientnet`, `convnext`, `vit`), any torchvision name (`resnet18`, `efficientnet_v2_s` ...), or `timm:<name>` (includes Hugging Face Hub models, `pip install timm`). Or pass your own `model=nn.Module`.

Options: `class_weight="balanced"`, `augment=False` or your own transform, `image_size=256`, `val_split=0.2`, `patience=3`, `pretrained=True`, `finetune=True`.

`clf.evaluate("data/test")`, `clf.predict(["a.jpg", "b.jpg"])`, `clf.save("m.pth")`, `ImageClassifier.load("m.pth")`, `clf.export_onnx("m.onnx")`.
