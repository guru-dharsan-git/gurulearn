import numpy as np
import pytest

pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("albumentations")

from gurulearn.ocr import (  # noqa: E402
    OCRPredictor,
    OCRTrainer,
    load_class_names,
    rebalance_splits,
    shuffle_augment,
)
from gurulearn.ocr.model import _parse_yolo_to_ids, load_guruocr  # noqa: E402

CHARS = ["A", "B", "C"]


def _make_dataset(root, n_train=30, n_valid=6, n_test=6):
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("valid", n_valid), ("test", n_test)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            seq = rng.integers(0, 3, rng.integers(2, 5))
            img = np.full((64, 256, 3), 255, np.uint8)
            lines = []
            for j, c in enumerate(seq):
                x = 20 + j * 50
                cv2.putText(img, CHARS[c], (x, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
                lines.append(f"{c} {(x + 18) / 256:.4f} 0.5 {40 / 256:.4f} 0.7")
            cv2.imwrite(str(root / split / "images" / f"{split}{i}.png"), img)
            (root / split / "labels" / f"{split}{i}.txt").write_text("\n".join(lines))
    return root


@pytest.mark.parametrize("yaml_text", [
    "names: ['A', 'B', 'C']\n",
    "names: {0: A, 1: B, 2: C}\n",
    "nc: 3\nnames:\n  - A\n  - B\n  - C\n",
    "names:\n  0: A\n  1: 'B'\n  2: C\ntrain: x\n",
])
def test_load_class_names_formats(tmp_path, yaml_text):
    (tmp_path / "data.yaml").write_text(yaml_text)
    assert load_class_names(tmp_path / "data.yaml") == CHARS


def test_load_class_names_fallback_without_pyyaml(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "yaml":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    (tmp_path / "data.yaml").write_text("names:\n  0: A\n  1: B\n  2: C\n")
    assert load_class_names(tmp_path / "data.yaml") == CHARS


def test_yolo_parser_is_robust(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("2.0 0.9 0.5 0.1 0.1\ngarbage line\n0 0.1 0.5 0.1 0.1\n9 0.5 0.5 0.1 0.1\n")
    assert _parse_yolo_to_ids(str(p), 3) == [0, 2]


def test_train_evaluate_predict(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    (root / "data.yaml").write_text("names:\n  0: A\n  1: B\n  2: C\n")
    trainer = OCRTrainer(root, tmp_path / "out", hidden=32, num_layers=1)
    hist = trainer.train(epochs=2, batch_size=8, patience=1, verbose=False)
    assert len(hist.val_acc) >= 1

    model_path = tmp_path / "out" / "best_model.guruocr"
    assert model_path.exists()  # saved even when sequence accuracy is still 0
    state, meta = load_guruocr(model_path)
    for k, v in trainer.model.state_dict().items():  # trainer holds the best weights
        assert np.allclose(v.cpu().numpy(), state[k].numpy()), k

    result = trainer.evaluate("test", verbose=False)
    assert 0.0 <= result.accuracy <= 1.0

    pred = OCRPredictor(model_path, device="cpu")
    img = cv2.imread(str(root / "test" / "images" / "test0.png"))
    for inp in (img, cv2.cvtColor(img, cv2.COLOR_BGR2BGRA), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                img.astype(np.float32) / 255.0, str(root / "test" / "images" / "test0.png")):
        r = pred.predict(inp)
        assert isinstance(r.text, str)


def test_other_image_heights_work(tmp_path):
    root = _make_dataset(tmp_path / "ds", 8, 2, 0)
    (root / "data.yaml").write_text("names: ['A', 'B', 'C']\n")
    OCRTrainer(root, tmp_path / "o", img_h=64, hidden=16, num_layers=1).train(
        epochs=1, batch_size=4, verbose=False)
    with pytest.raises(ValueError):
        OCRTrainer(root, tmp_path / "o", img_h=32)


def test_augment_and_rebalance(tmp_path):
    root = _make_dataset(tmp_path / "ds", 10, 2, 2)
    (root / "data.yaml").write_text("names: ['A', 'B', 'C']\n")
    res = shuffle_augment(root, num_output=12, doubles=4, verbose=False)
    assert res.total_synthetic == 12
    out = tmp_path / "ds_augmented"
    keep = out / "train" / "images" / "readme.md"
    keep.write_text("not an image")
    rb = rebalance_splits(out)
    assert sum(c[0] for c in rb.split_counts.values()) == rb.total_images
    assert keep.exists()  # non-image files are not deleted
