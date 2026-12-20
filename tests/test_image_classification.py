import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402

from gurulearn import ImageClassifier  # noqa: E402


@pytest.fixture
def image_dir(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for cls, color in [("red", (230, 20, 20)), ("blue", (20, 20, 230))]:
        d = tmp_path / "train" / cls
        d.mkdir(parents=True)
        for i in range(10):
            arr = np.clip(np.array(color) + rng.integers(-20, 20, (32, 32, 3)), 0, 255)
            Image.fromarray(arr.astype(np.uint8)).save(d / f"{i}.png")
            rows.append({"path": f"train/{cls}/{i}.png", "label": cls})
    pd.DataFrame(rows).to_csv(tmp_path / "data.csv", index=False)
    return tmp_path


def _clf():
    c = ImageClassifier(device="cpu")
    c._get_optimal_workers = lambda: 0
    return c


def test_train_save_load_predict(image_dir):
    c = _clf()
    out = image_dir / "out" / "m.pth"
    _, hist = c.train(train_dir=image_dir / "train", epochs=2, model_name="simple_cnn",
                      batch_size=4, save_path=out, save_plots=True)
    assert len(hist.val_acc) == 2
    assert hist.best_val_acc == max(hist.val_acc)
    assert json.loads(out.with_suffix(".json").read_text())["model_name"] == "simple_cnn"
    assert (out.parent / "confusion_matrix.png").exists()

    r = c.predict(image=Image.new("L", (40, 40), 128), top_k=5)  # grayscale input
    assert len(r.top_k) == 2

    loaded = _clf()
    loaded.load(out)
    assert loaded.model_name == "simple_cnn"
    assert loaded.predict(image_dir / "train" / "red" / "0.png").class_name in {"red", "blue"}


def test_best_weights_are_a_snapshot(image_dir, monkeypatch):
    """The restored 'best' weights must be the ones from the best epoch."""
    c = _clf()
    accs = iter([(0.1, 0.9), (5.0, 0.1), (5.0, 0.1)])
    snapshots = []
    original = ImageClassifier._evaluate

    def fake_eval(self, model, loader, criterion):
        original(self, model, loader, criterion)
        snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(accs)

    monkeypatch.setattr(ImageClassifier, "_evaluate", fake_eval)
    model, _ = c.train(train_dir=image_dir / "train", epochs=3, model_name="simple_cnn",
                       batch_size=4, save_path=image_dir / "o" / "m.pth", save_plots=False)
    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), snapshots[0][k].cpu()), k


def test_csv_input_uses_consistent_labels(image_dir):
    c = _clf()
    c.train(csv_file=image_dir / "data.csv", img_column="path", label_column="label",
            epochs=1, model_name="simple_cnn", batch_size=4,
            save_path=image_dir / "o2" / "m.pth", save_plots=False)
    assert c.classes == ["blue", "red"]


def test_inception_build_and_input_size():
    c = _clf()
    m = c._select_model(3, 0, "inceptionv3", pretrained=False)
    assert c.input_size == (299, 299)
    m.train()
    out = m(torch.randn(2, 3, 299, 299))
    assert isinstance(out, torch.Tensor) and out.shape == (2, 3)
