import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from gurulearn import CTScanProcessor  # noqa: E402


def _write(path, img):
    ok, buf = cv2.imencode(path.suffix, img)
    assert ok
    buf.tofile(str(path))


def test_process_and_batch(tmp_path):
    rng = np.random.default_rng(0)
    img = (rng.random((64, 64)) * 255).astype(np.uint8)
    src = tmp_path / "in"
    src.mkdir()
    _write(src / "scan_é.png", img)  # non-ASCII name
    (src / "notes.txt").write_text("x")

    p = CTScanProcessor()
    res = p.process_ct_scan(src / "scan_é.png", tmp_path / "out", compare=True, verbose=False)
    assert res.output_path.exists()
    assert res.comparison_path is not None and res.comparison_path.exists()
    assert res.processed.shape == img.shape

    results = p.process_batch(src, tmp_path / "out2", verbose=False)
    assert len(results) == 1


def test_metrics_identical_images():
    img = np.full((8, 8), 100, np.uint8)
    m = CTScanProcessor().evaluate_quality(img, img)
    assert m.mse == 0 and m.psnr == float("inf")


def test_invalid_parameters():
    with pytest.raises(ValueError):
        CTScanProcessor(kernel_size=0)
