# Images — `ImageClassifier`

```python
clf = gl.ImageClassifier().fit("data/train", model_name="mobilenet", epochs=10)
clf = gl.ImageClassifier().fit(df, target="label", image_column="path")
```

`model_name`: built-in (`simple_cnn`, `vgg16`, `resnet50`, `mobilenet`, `inceptionv3`, `densenet`, `efficientnet`, `convnext`, `vit`), any torchvision name (`resnet18`, `efficientnet_v2_s` ...), or `timm:<name>` (includes Hugging Face Hub models, `pip install timm`). Or pass your own `model=nn.Module`.

Options: `class_weight="balanced"`, `augment=False` or your own transform, `image_size=256`, `val_split=0.2`, `patience=3`, `pretrained=True`, `finetune=True`.

`clf.evaluate("data/test")`, `clf.predict(["a.jpg", "b.jpg"])`, `clf.save("m.pth")`, `ImageClassifier.load("m.pth")`, `clf.export_onnx("m.onnx")`.

## Reference

PyTorch-based image classification with 9 model architectures.

### Data Loading Options

```python
from gurulearn import ImageClassifier

clf = ImageClassifier()

# Option 1: From directory structure (data/train/{class_name}/*.jpg)
model, history = clf.train(train_dir="data/train", test_dir="data/test")

# Option 2: From CSV file
model, history = clf.train(
    csv_file="data.csv",
    img_column="image_path",
    label_column="class"
)
```

### Training Parameters

```python
model, history = clf.train(
    train_dir="data/train",
    epochs=20,
    batch_size=32,
    model_name="resnet50",     # See models below
    finetune=True,             # Finetune all layers
    learning_rate=0.001,
    use_amp=True,              # Mixed precision (GPU)
    save_path="model.pth"
)
```

### Any backbone, your own network, imbalanced data

```python
clf = ImageClassifier().fit("data/train", model_name="resnet18")      # any torchvision model
clf = ImageClassifier().fit("data/train", model_name="timm:convnext_nano")  # timm / Hugging Face Hub
clf = ImageClassifier().fit(df, target="label", image_column="path",
                            class_weight="balanced", patience=3, image_size=256)
clf.train(train_dir="data/train", model=my_nn_module)                 # your own nn.Module
clf.evaluate("data/test")                                             # accuracy, F1, per-class report
clf = ImageClassifier.load("model.pth")                               # ready to predict
clf.predict(["a.jpg", "b.jpg"])                                       # paths, PIL images or arrays
```

### Available Models

| Model | Best For | Parameters |
|-------|----------|------------|
| `simple_cnn` | Small datasets (<1K) | 3M |
| `vgg16` | General purpose | 138M |
| `resnet50` | Large datasets | 25M |
| `mobilenet` | Mobile deployment | 3.5M |
| `inceptionv3` | Fine-grained | 23M |
| `densenet` | Feature reuse | 8M |
| `efficientnet` | Accuracy/size balance | 5M |
| `convnext` | Modern CNN | 28M |
| `vit` | Vision Transformer | 86M |

### Prediction

```python
# Load saved model
clf.load("model.pth", model_name="resnet50")

# Single image prediction
result = clf.predict("image.jpg", top_k=3)
print(result.class_name)       # "cat"
print(result.probability)      # 0.95
print(result.top_k)            # [("cat", 0.95), ("dog", 0.03), ...]

# From PIL Image
from PIL import Image
result = clf.predict(image=Image.open("image.jpg"))

# Export for production
clf.export_onnx("model.onnx")
```
